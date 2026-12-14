"""Inference: directory of OAM tiles -> scale -> windows -> ONNX -> seagrass probability. Nothing is decoded here.

1. `preprocess_chip`: `model_gsd_m` (a tile at the training zoom is used as it is; a coarser one is upscaled), then
   fixed-size windows.
2. the ONNX graph (`image (N, 3, 256, 256)` -> `probability (N, 256, 256)`): no keys. Windows go through it at most
   `WINDOW_BATCH` at a time, so peak memory does not grow with the chip: a z23 chip is 1 window, but a coarser chip
   is upscaled to the model resolution and has 4x the windows per zoom level (z21: 16, z20: 64). Measured with
   onnxruntime on 2 threads (ConvNeXt UPerNet): 1 window 0.3 GB, 4 windows 0.6 GB, 16 windows 1.7 GB peak.

`predict_session` returns each chip's stitched probability and metadata. The rest is the postprocess
(`postprocess.py`, `postprocess_outputs`): decode with the `PostprocessParams` keys, then georeference to EPSG:4326.
A fAIr pack's `predict` calls both.
"""

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from .params import parse_preprocess_params
from .preprocess import PreprocessMeta, preprocess_chip, stitch_windows

log = logging.getLogger(__name__)

WINDOW_BATCH = 4  # windows per ONNX call: about 0.6 GB peak, for a 2 vCPU / 4 GB inference server


def list_images(input_dir: str | Path) -> list[Path]:
    """Chip files of a directory (png / tif / jpg)."""
    root = Path(input_dir)
    patterns = ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg")
    files = sorted(path for pattern in patterns for path in root.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No input images found in {root}")
    return files


def run_windows(session: Any, windows: np.ndarray, batch: int = WINDOW_BATCH) -> np.ndarray:
    """The windows of one chip through the session, `batch` per call: `(N, 3, w, w)` -> `(N, w, w)` probability.

    Same result as one call with all N windows (each window is predicted on its own); only peak memory changes.
    """
    if batch < 1:
        raise ValueError(f"batch must be at least 1, got {batch}")
    input_name = session.get_inputs()[0].name
    parts = [session.run(None, {input_name: windows[i : i + batch]})[0] for i in range(0, len(windows), batch)]
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def predict_chip(
    session: Any, image_path: str | Path, params: dict[str, Any] | None
) -> tuple[np.ndarray, PreprocessMeta]:
    """One chip, stages 1 and 2: its `(H', W')` seagrass probability in model pixels and the metadata to map it back."""
    windows, meta = preprocess_chip(image_path, parse_preprocess_params(params))
    log.debug(
        "%s: scale %.3f -> %dx%d px, %d window(s)",
        Path(image_path).name, meta.scale_x, meta.resized_width, meta.resized_height, len(windows),
    )  # fmt: skip
    return stitch_windows(run_windows(session, windows), meta), meta


def predict_session(
    session: Any, input_images: str | Path, params: dict[str, Any] | None
) -> list[tuple[Path, np.ndarray, PreprocessMeta]]:
    """Inference for every chip of a directory: `[(chip path, seagrass probability, metadata), ...]`.

    Nothing is decoded and nothing is georeferenced here; `postprocess_outputs` does that.
    """
    started = time.time()
    outputs = [(path, *predict_chip(session, path, params)) for path in list_images(input_images)]
    log.info("predict_session: %d chips in %.1fs", len(outputs), time.time() - started)
    return outputs
