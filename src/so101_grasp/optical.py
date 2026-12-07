"""Recompute the pixel-drift fields from native grayscale camera frames."""

import cv2
import numpy as np


def surface_features(reference, roi, max_points=80):
    """Detect texture in the selected object surface on the reference frame."""
    x0, y0, x1, y1 = roi
    height, width = reference.shape
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Surface ROI is outside the reference image.")
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    points = cv2.goodFeaturesToTrack(
        reference, maxCorners=max_points, qualityLevel=0.012, minDistance=3, mask=mask
    )
    if points is None or len(points) < 3:
        raise ValueError("Too little texture to measure surface drift.")
    return points


def feature_displacements(reference, image, points):
    """Return one native-pixel displacement per point, rejecting lost correspondences."""
    if (
        reference.ndim != 2
        or reference.shape != image.shape
        or reference.dtype != np.uint8
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected equally sized uint8 grayscale camera frames.")
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a nonempty set of finite image coordinates.")
    options = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    }
    tracked, good, _ = cv2.calcOpticalFlowPyrLK(
        reference, image, points, None, **options
    )
    if not good.all() or not np.isfinite(tracked).all():
        raise ValueError("One or more reference features were lost.")
    back, good, _ = cv2.calcOpticalFlowPyrLK(image, reference, tracked, None, **options)
    if (
        not good.all()
        or not np.isfinite(back).all()
        or np.linalg.norm(back - points, axis=2).max() >= 1
    ):
        raise ValueError(
            "Feature tracking failed the one-pixel forward/backward check."
        )
    return np.linalg.norm(tracked - points, axis=2).ravel()
