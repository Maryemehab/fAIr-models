"""Prediction for the seagrass UPerNet. Serving imports this module, so it imports nothing from ZenML or MLflow.

Every chip is scaled to the training resolution (`params.MODEL_GSD_M`, 1.84 cm) before the model: a zoom-23 chip is
used as it is, a coarser one (zoom 22 or 21) is upscaled and cut into 256 px windows. The ONNX graph returns a
seagrass probability per pixel; `postprocess.py` thresholds it and traces EPSG:4326 polygons.
"""

from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

from .postprocess import postprocess_outputs
from .preprocess import preprocess_chip
from .serve import predict_session

CHIP_PATTERN = "*.tif"


def chips_dir(href: str) -> Path:
    """A local folder of the chips at `href` (an s3:// prefix is downloaded to the local cache)."""
    return resolve_directory(href, CHIP_PATTERN)


def preprocess(image_path: Any) -> Any:
    """One chip -> `(N, 3, 256, 256)` float32 windows in [0, 1] at the model resolution."""
    windows, _ = preprocess_chip(image_path)
    return windows


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """`predict_session` output (probability per chip) -> EPSG:4326 seagrass polygons as a FeatureCollection."""
    return postprocess_outputs(raw_output, params)


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Seagrass polygons for every chip of `input_images["image"]`; `params` may set `confidence_threshold`,
    `min_area_m2` and `simplify_m`."""
    return postprocess(predict_session(session, chips_dir(input_images[IMAGE_INPUT]), params), params)
