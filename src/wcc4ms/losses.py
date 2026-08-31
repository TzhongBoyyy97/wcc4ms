"""Official WCC4MS losses corresponding to paper Eqs. (7-11)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def dice_loss(logits: Tensor, target: Tensor, eps: float = 1e-5) -> Tensor:
    probabilities = logits.sigmoid()
    reduce_dims = tuple(range(1, probabilities.ndim))
    intersection = (probabilities * target).sum(dim=reduce_dims)
    denominator = probabilities.square().sum(dim=reduce_dims) + target.square().sum(dim=reduce_dims)
    return (1.0 - (2.0 * intersection + eps) / (denominator + eps)).mean()


def box_iou_3d(boxes_a: Tensor, boxes_b: Tensor, eps: float = 1e-7) -> Tensor:
    """Aligned IoU for normalized ``z1,y1,x1,z2,y2,x2`` boxes."""

    low = torch.maximum(boxes_a[:, :3], boxes_b[:, :3])
    high = torch.minimum(boxes_a[:, 3:], boxes_b[:, 3:])
    intersection = (high - low).clamp_min(0).prod(dim=1)
    volume_a = (boxes_a[:, 3:] - boxes_a[:, :3]).clamp_min(0).prod(dim=1)
    volume_b = (boxes_b[:, 3:] - boxes_b[:, :3]).clamp_min(0).prod(dim=1)
    union = volume_a + volume_b - intersection
    return intersection / (union + eps)


def sigmoid_focal_loss(
    logits: Tensor,
    targets: Tensor,
    gamma: float = 1.0,
    alpha: float = 0.25,
    normalizer: float = 1.0,
) -> Tensor:
    cross_entropy = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = logits.sigmoid()
    probability_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
    loss = cross_entropy * (1.0 - probability_t).pow(gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss.sum() / max(float(normalizer), 1.0)


def _positive_grid_indices(boxes: Tensor, grid_shape: tuple[int, int, int]) -> Tensor:
    centers = 0.5 * (boxes[:, :3] + boxes[:, 3:])
    scale = boxes.new_tensor(grid_shape)
    indices = torch.floor(centers * scale).long()
    maximum = torch.tensor(grid_shape, device=boxes.device, dtype=torch.long) - 1
    return torch.minimum(torch.maximum(indices, torch.zeros_like(indices)), maximum)


def detection_loss(
    objectness_logits: Tensor,
    predicted_boxes: Tensor,
    target_boxes: Tensor,
    has_box: Tensor,
    focal_gamma: float = 1.0,
    focal_alpha: float = 0.25,
) -> tuple[Tensor, Tensor]:
    """FCOS-style center assignment with focal classification and 3D IoU loss."""

    has_box = has_box.bool()
    target_objectness = torch.zeros_like(objectness_logits)
    valid_batch = torch.nonzero(has_box, as_tuple=False).flatten()
    if valid_batch.numel() == 0:
        zero = objectness_logits.sum() * 0.0
        return zero, zero

    valid_boxes = target_boxes[valid_batch]
    indices = _positive_grid_indices(valid_boxes, tuple(objectness_logits.shape[-3:]))
    target_objectness[valid_batch, 0, indices[:, 0], indices[:, 1], indices[:, 2]] = 1.0
    classification = sigmoid_focal_loss(
        objectness_logits,
        target_objectness,
        gamma=focal_gamma,
        alpha=focal_alpha,
        normalizer=valid_batch.numel(),
    )
    selected_boxes = predicted_boxes[valid_batch, :, indices[:, 0], indices[:, 1], indices[:, 2]]
    regression = (1.0 - box_iou_3d(selected_boxes, valid_boxes)).mean()
    return classification, regression


def bernoulli_kl(logits_p: Tensor, logits_q: Tensor, eps: float = 1e-6) -> Tensor:
    """Voxel-wise Bernoulli KL(p || q), matching Eq. (9)."""

    p = logits_p.sigmoid().clamp(eps, 1.0 - eps)
    q = logits_q.sigmoid().clamp(eps, 1.0 - eps)
    return (p * (p.log() - q.log()) + (1.0 - p) * ((1.0 - p).log() - (1.0 - q).log())).mean()


class WCC4MSLoss(nn.Module):
    def __init__(
        self,
        dice_weight: float = 1.0,
        detection_weight: float = 1.0,
        kl_weight: float = 0.5,
        domain_weight: float = 0.1,
        focal_gamma: float = 1.0,
        focal_alpha: float = 0.25,
        symmetric_kl: bool = False,
    ) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.detection_weight = float(detection_weight)
        self.kl_weight = float(kl_weight)
        self.domain_weight = float(domain_weight)
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = float(focal_alpha)
        self.symmetric_kl = bool(symmetric_kl)

    def _kl(self, logits_a: Tensor, logits_b: Tensor) -> Tensor:
        loss = bernoulli_kl(logits_a, logits_b)
        if self.symmetric_kl:
            loss = 0.5 * (loss + bernoulli_kl(logits_b, logits_a))
        return loss

    def forward(self, outputs: dict, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        smooth = outputs["smooth"]
        sharp = outputs["sharp"]
        smooth_seg = smooth["segmentation_logits"]
        sharp_seg = sharp["segmentation_logits"]
        reference = smooth_seg
        zero = reference.sum() * 0.0

        has_mask = batch["has_mask"].bool()
        has_box = batch["has_box"].bool()
        masks = batch["mask"].float()
        boxes = batch["box"].float()
        domains = batch["domain"].long()

        segmentation = zero
        if has_mask.any():
            segmentation = dice_loss(smooth_seg[has_mask], masks[has_mask])
            segmentation = segmentation + dice_loss(sharp_seg[has_mask], masks[has_mask])

        detection = zero
        for branch in (smooth, sharp):
            det = branch["detection"]
            classification, regression = detection_loss(
                det["objectness_logits"],
                det["boxes"],
                boxes,
                has_box,
                focal_gamma=self.focal_gamma,
                focal_alpha=self.focal_alpha,
            )
            detection = detection + classification + regression

        domain = F.cross_entropy(smooth["domain_logits"], domains)
        domain = domain + F.cross_entropy(sharp["domain_logits"], domains)

        consistency = zero
        if has_mask.any():
            consistency = consistency + self._kl(smooth_seg[has_mask], sharp_seg[has_mask])
        if has_box.any():
            smooth_objectness = smooth["detection"]["objectness_logits"][has_box]
            sharp_objectness = sharp["detection"]["objectness_logits"][has_box]
            consistency = consistency + self._kl(smooth_objectness, sharp_objectness)

        total = (
            self.dice_weight * segmentation
            + self.detection_weight * detection
            + self.kl_weight * consistency
            + self.domain_weight * domain
        )
        return {
            "loss": total,
            "dice_loss": segmentation,
            "detection_loss": detection,
            "kl_loss": consistency,
            "domain_loss": domain,
        }
