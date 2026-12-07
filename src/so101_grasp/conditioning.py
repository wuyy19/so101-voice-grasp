"""Prepare the same three RGB views and ten state channels used for policy training."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .grounding import pixel_box as _pixel_box


def pixel_box(coords, coord_size):
    # Dataset annotations may be NumPy integers; convert to plain scalars first.
    return _pixel_box(
        np.asarray(coords).tolist(), tuple(np.asarray(coord_size).tolist())
    )


def state_with_box(state6, bbox_xyxy, coord_size):
    """Append normalized center x/y and width/height to a single or batched state."""
    left, top, right, bottom = pixel_box(bbox_xyxy, coord_size)
    width, height = coord_size
    state = np.asarray(state6, dtype=np.float32)
    if state.ndim == 0 or state.shape[-1] != 6 or not np.isfinite(state).all():
        raise ValueError("Expected six finite joint positions.")
    features = np.array(
        [
            (left + right + 1) / (2 * width),
            (top + bottom + 1) / (2 * height),
            (right - left + 1) / width,
            (bottom - top + 1) / height,
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [state, np.broadcast_to(features, (*state.shape[:-1], 4))], axis=-1
    )


def _rgb(image):
    rgb = np.asarray(image)
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or min(rgb.shape[:2]) < 1
    ):
        raise ValueError("Expected a non-empty HWC uint8 RGB image.")
    return rgb


def ref_with_box(front0, bbox_xyxy, coord_size=None, *, line_width=3):
    """Draw the red reference box in the original coordinate system before scaling."""
    rgb = _rgb(front0)
    size = (rgb.shape[1], rgb.shape[0])
    source = size if coord_size is None else tuple(coord_size)
    box = pixel_box(bbox_xyxy, source)
    if type(line_width) is not int or line_width < 1:
        raise ValueError("Expected a positive integer line width.")
    mask = Image.new("L", source)
    ImageDraw.Draw(mask).rectangle(box, outline=255, width=line_width)
    if source != size:
        mask = mask.resize(size, Image.Resampling.BOX)
    ref = Image.composite(Image.new("RGB", size, "red"), Image.fromarray(rgb), mask)
    return np.asarray(ref)


def live_inputs(front, wrist, clean_first_frame, bbox_xyxy, state6):
    """Return three 192 × 144 RGB arrays plus a 10D float32 state for one time step."""
    raw = _rgb(front)
    first = _rgb(clean_first_frame)
    if first.shape != raw.shape:
        raise ValueError(
            "The front and reference frames must have the same image dimensions."
        )
    state = state_with_box(state6, bbox_xyxy, (raw.shape[1], raw.shape[0]))
    if state.shape != (10,):
        raise ValueError("Expected a single six-joint state.")
    ref = ref_with_box(first, bbox_xyxy)
    views = tuple(
        cv2.resize(view, (192, 144), interpolation=cv2.INTER_AREA)
        for view in (raw, _rgb(wrist), ref)
    )
    return (*views, state)
