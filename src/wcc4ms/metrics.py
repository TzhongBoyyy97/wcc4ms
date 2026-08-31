"""Official WCC4MS Dice and HD95 evaluation metrics."""

from collections.abc import Sequence

import numpy as np


def dice_score(prediction: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if not prediction.any() and not target.any():
        return 1.0
    intersection = np.logical_and(prediction, target).sum()
    return float((2.0 * intersection + eps) / (prediction.sum() + target.sum() + eps))


def hd95(
    prediction: np.ndarray,
    target: np.ndarray,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
) -> float:
    """Symmetric surface HD95 in physical units."""

    try:
        from scipy.ndimage import binary_erosion, distance_transform_edt
    except ImportError as exc:
        raise ImportError("scipy is required to compute HD95") from exc

    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if not prediction.any() and not target.any():
        return 0.0
    if not prediction.any() or not target.any():
        return float("inf")
    prediction_surface = np.logical_xor(prediction, binary_erosion(prediction))
    target_surface = np.logical_xor(target, binary_erosion(target))
    target_distance = distance_transform_edt(~target_surface, sampling=spacing)
    prediction_distance = distance_transform_edt(~prediction_surface, sampling=spacing)
    distances = np.concatenate(
        (target_distance[prediction_surface], prediction_distance[target_surface])
    )
    return float(np.percentile(distances, 95))


class RunningSegmentationMetrics:
    def __init__(self) -> None:
        self.dice_values = []
        self.hd95_values = []

    def update(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        spacing: Sequence[float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.dice_values.append(dice_score(prediction, target))
        self.hd95_values.append(hd95(prediction, target, spacing))

    def compute(self) -> dict[str, float]:
        if not self.dice_values:
            return {"dice": float("nan"), "hd95": float("nan"), "cases": 0}
        hd95_array = np.asarray(self.hd95_values, dtype=np.float64)
        return {
            "dice": float(np.mean(self.dice_values)),
            "hd95": float(np.mean(hd95_array)),
            "cases": len(self.dice_values),
        }
