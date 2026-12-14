"""fAIr ZenML pipelines for the seagrass UPerNet on a ConvNeXt V2-Tiny encoder (zoom-23 drone imagery).

Every chip is scaled to the training resolution (`params.MODEL_GSD_M`, 1.84 cm) before the model: a zoom-23 chip is
used as it is, a coarser one (zoom 22 or 21) is upscaled and cut into 256 px windows. The ONNX graph returns a
seagrass probability per pixel; `postprocess.py` thresholds it and traces EPSG:4326 polygons.

Training, evaluation and export import torch and timm inside the steps, so the serving image needs neither.
"""

import io
import os
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics

from .params import PostprocessParams
from .postprocess import postprocess_outputs
from .preprocess import preprocess_chip
from .serve import predict_session

CHIP_PATTERN = "*.tif"
METRIC_KEYS = ("iou", "f1", "precision", "recall")


def _chips_dir(href: str) -> Path:
    """A local folder of the chips at `href` (an s3:// prefix is downloaded to the local cache)."""
    return resolve_directory(href, CHIP_PATTERN)


def _labels_path(href: str) -> Path:
    """The local labels GeoJSON, or a local folder that holds exactly one."""
    if href.lower().endswith((".geojson", ".json")):
        return resolve_path(href)
    return resolve_directory(href, "*.geojson")


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() and os.getenv("FAIR_FORCE_CPU") != "1" else "cpu"


def preprocess(image_path: Any) -> Any:
    """One chip -> `(N, 3, 256, 256)` float32 windows in [0, 1] at the model resolution."""
    windows, _ = preprocess_chip(image_path)
    return windows


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """`predict_session` output (probability per chip) -> EPSG:4326 seagrass polygons as a FeatureCollection."""
    return postprocess_outputs(raw_output, params)


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Seagrass polygons for every chip of `input_images["image"]`; `params` may set `confidence_threshold` and the
    postprocess sizes (`min_area_m2`, `fill_holes_m2`, `simplify_m`, `open_m`, `close_m`)."""
    return postprocess(predict_session(session, _chips_dir(input_images["image"]), params), params)


@step
def split_dataset(
    dataset_chips: dict[str, str], dataset_labels: str, hyperparameters: dict[str, Any]
) -> Annotated[dict[str, Any], "split_info"]:
    from .dataset import list_chip_paths, spatial_split

    val_ratio = float(hyperparameters.get("val_ratio", 0.2))
    seed = int(hyperparameters.get("split_seed", 42))
    block_size = int(hyperparameters.get("block_size", 4))
    names = [path.name for path in list_chip_paths(_chips_dir(dataset_chips["image"]))]
    train, val = spatial_split(names, val_ratio, seed, block_size=block_size)
    if not train or not val:
        raise ValueError(
            f"The spatial split needs chips in at least two blocks of {block_size} x {block_size} tiles; "
            f"got {len(train)} train and {len(val)} validation chips"
        )
    info = {
        "strategy": "spatial",
        "description": "Whole blocks of block_size x block_size OAM tiles go to train or validation.",
        "val_ratio": len(val) / len(names),
        "seed": seed,
        "block_size": block_size,
        "train_count": len(train),
        "val_count": len(val),
        "train_chip_names": train,
        "val_chip_names": val,
    }
    log_metadata(metadata={"fair/split": info})
    return info


@step(output_materializers={"trained_model_artifact": CheckpointBytesMaterializer})
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int = 2,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[bytes, "trained_model_artifact"]:
    import mlflow
    import torch

    from .params import parse_train_params
    from .train import train

    if num_classes != 2:
        raise ValueError(f"Expected two classes (background and seagrass), got {num_classes}")
    chips = _chips_dir(dataset_chips["image"])
    cfg = parse_train_params({**hyperparameters, "device": _device()})

    def log_epoch(epoch: int, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=epoch)  # ty: ignore[possibly-missing-attribute]

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        result = train(
            train_images_dir=chips,
            train_labels=_labels_path(dataset_labels),
            val_images_dir=chips,
            val_labels=_labels_path(dataset_labels),
            cfg=cfg,
            checkpoint=resolve_path(base_model_weights),
            pretrained=False,
            train_names=split_info["train_chip_names"],
            val_names=split_info["val_chip_names"],
            on_epoch_end=log_epoch,
        )
    output = io.BytesIO()
    torch.save(result.model.state_dict(), output)
    return output.getvalue()


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    num_classes: int = 2,
) -> Annotated[dict[str, Any], "metrics"]:
    from .dataset import load_label_source
    from .evaluate import score_model
    from .export import build_model

    threshold = float(hyperparameters.get("confidence_threshold", PostprocessParams.threshold))
    chips = _chips_dir(dataset_chips["image"])
    labels = load_label_source(_labels_path(dataset_labels))
    device = _device()

    def score(weights: Any) -> dict[str, float]:
        model = build_model(weights=weights).to(device)
        results = score_model(
            model, images_dir=chips, labels=labels, names=split_info["val_chip_names"], thresholds=(threshold,)
        )
        return {f"seagrass_{key}": float(results[threshold][key]) for key in METRIC_KEYS}

    metrics = score(io.BytesIO(trained_model))
    log_evaluation_results(metrics)
    log_baseline_metrics(score(resolve_path(base_model_weights)))
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    from .export import build_model, export_onnx_bytes

    return export_onnx_bytes(build_model(weights=io.BytesIO(trained_model)))


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    return predict(load_session(model_uri), input_images, inference_params)


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    info = split_dataset(dataset_chips=dataset_chips, dataset_labels=dataset_labels, hyperparameters=hyperparameters)
    trained = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=info,
        num_classes=num_classes,
    )
    evaluate_model(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=info,
        base_model_weights=base_model_weights,
    )
    export_onnx(trained_model=trained)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any] | None = None,
) -> None:
    run_inference(model_uri=model_uri, input_images=input_images, inference_params=inference_params or {})
