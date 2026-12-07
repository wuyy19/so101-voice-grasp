"""Interpret a single Qwen-VL grounding result in the source image's coordinates."""

import json
from dataclasses import dataclass
from math import isfinite


def pixel_box(coords, coord_size):
    """Validate inclusive XYXY coordinates against (width, height)."""
    width, height = coord_size
    if any(type(n) is not int or n < 1 for n in (width, height)):
        raise ValueError("Image dimensions must be positive integers.")
    if len(coords) != 4 or any(
        type(n) not in (float, int) or not isfinite(n) or int(n) != n for n in coords
    ):
        raise ValueError("Expected four integer pixel coordinates.")
    left, top, right, bottom = map(int, coords)
    if not (0 <= left < right < width and 0 <= top < bottom < height):
        raise ValueError("Empty or out-of-frame target rectangle.")
    return left, top, right, bottom


@dataclass(frozen=True)
class Detection:
    found: bool
    label: str
    bbox_2d: tuple[float, float, float, float] | None

    def pixel_box(self, width, height):
        if self.bbox_2d is None:
            return None
        pixels = tuple(
            min(n - 1, round(edge * n / 1000))
            for edge, n in zip(self.bbox_2d, (width, height, width, height))
        )
        return pixel_box(pixels, (width, height))


def parse_detection(text):
    """Accept bare JSON or a fenced JSON response; a missing target carries no box."""
    lines = text.strip().splitlines()
    if (
        len(lines) >= 3
        and lines[0].lower() in ("```json", "```")
        and lines[-1] == "```"
    ):
        text = "\n".join(lines[1:-1])
    record = json.loads(text)
    if not isinstance(record, dict) or type(record.get("found")) is not bool:
        raise ValueError("Expected a detection object with a boolean found flag.")
    label = record.get("label")
    if not isinstance(label, str) or not label.strip() or "bbox_2d" not in record:
        raise ValueError("A detection needs a label and a bbox_2d field.")
    box = record["bbox_2d"]
    if not record["found"]:
        if box is not None:
            raise ValueError("A missing target must have a null box.")
        return Detection(False, label, None)
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(n) not in (int, float) or not 0 <= n <= 1000 for n in box)
    ):
        raise ValueError("Model coordinates must be finite numbers in [0, 1000].")
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("Target rectangle is empty or reversed.")
    return Detection(True, label, tuple(box))
