"""Official manifest-driven WCC4MS dataset and mixed-supervision sampler."""

from __future__ import annotations

import csv
import json
import math
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def load_volume(path: str) -> np.ndarray:
    """Load ``.npy``, ``.npz``, or NIfTI as a ``[D,H,W]`` float32 array."""

    volume_path = Path(path)
    name = volume_path.name.lower()
    if name.endswith(".npy"):
        array = np.load(volume_path, allow_pickle=False)
    elif name.endswith(".npz"):
        archive = np.load(volume_path, allow_pickle=False)
        if not archive.files:
            raise ValueError(f"Empty npz archive: {volume_path}")
        array = archive[archive.files[0]]
    elif name.endswith((".nii", ".nii.gz")):
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError("Install nibabel to read NIfTI files") from exc
        array = np.asarray(nib.load(str(volume_path)).dataobj).transpose(2, 1, 0)
    else:
        raise ValueError(f"Unsupported volume format: {volume_path}")
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D volume at {volume_path}, got {array.shape}")
    return array


def mask_to_box(mask: np.ndarray) -> np.ndarray:
    foreground = np.argwhere(mask > 0)
    if foreground.size == 0:
        raise ValueError("Mask contains no foreground voxels")
    low = foreground.min(axis=0).astype(np.float32)
    high = (foreground.max(axis=0) + 1).astype(np.float32)
    return np.concatenate((low, high))


def parse_box(annotation: str, base_dir: Path) -> np.ndarray:
    """Read one voxel-space box from inline CSV text or a JSON file."""

    possible_path = Path(annotation)
    if not possible_path.is_absolute():
        possible_path = base_dir / possible_path
    if possible_path.suffix.lower() == ".json" and possible_path.exists():
        with possible_path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        if isinstance(value, dict):
            value = value.get("box", value.get("bbox"))
        annotation_values = value
    else:
        annotation_values = annotation.replace(";", ",").split(",")
    box = np.asarray([float(v) for v in annotation_values], dtype=np.float32)
    if box.shape != (6,):
        raise ValueError(f"A box must have 6 values, got {annotation!r}")
    if np.any(box[3:] <= box[:3]):
        raise ValueError(f"Invalid box corners: {box.tolist()}")
    return box


def crop_volume(
    volume: np.ndarray,
    start: Sequence[int],
    size: Sequence[int],
    pad_value: float,
) -> np.ndarray:
    """Crop at an integer start, padding out-of-volume regions when needed."""

    start_array = np.asarray(start, dtype=np.int64)
    size_array = np.asarray(size, dtype=np.int64)
    shape = np.asarray(volume.shape, dtype=np.int64)
    pad_before = np.maximum(-start_array, 0)
    pad_after = np.maximum(start_array + size_array - shape, 0)
    padded = np.pad(
        volume,
        tuple((int(a), int(b)) for a, b in zip(pad_before, pad_after)),
        mode="constant",
        constant_values=pad_value,
    )
    adjusted_start = start_array + pad_before
    slices = tuple(
        slice(int(origin), int(origin + extent))
        for origin, extent in zip(adjusted_start, size_array)
    )
    return np.asarray(padded[slices])


def lesion_crop_start(box: np.ndarray, patch_size: Sequence[int]) -> np.ndarray:
    center = 0.5 * (box[:3] + box[3:])
    return np.floor(center - 0.5 * np.asarray(patch_size)).astype(np.int64)


def normalize_image(
    image: np.ndarray,
    method: str = "window",
    hu_window: Sequence[float] = (-1000.0, 400.0),
) -> np.ndarray:
    if method == "window":
        low, high = (float(v) for v in hu_window)
        if high <= low:
            raise ValueError("hu_window upper bound must be greater than lower bound")
        return ((np.clip(image, low, high) - low) / (high - low)).astype(np.float32)
    if method == "zscore":
        std = max(float(image.std()), 1e-6)
        return ((image - float(image.mean())) / std).astype(np.float32)
    if method == "none":
        return image.astype(np.float32)
    raise ValueError(f"Unknown normalization method: {method}")


class MixedSupervisionDataset(Dataset):
    """One manifest row per lesion candidate.

    Mask rows point to a volume-sized binary mask.  Box rows store one inline
    voxel-space box or point to a JSON file containing one box.  Both are
    converted to a lesion-centered patch and a normalized box target.
    """

    required_columns: ClassVar[frozenset[str]] = frozenset(
        {"image", "label_type", "annotation", "domain"}
    )

    def __init__(
        self,
        manifest: str,
        patch_size: Sequence[int] = (96, 96, 96),
        hu_window: Sequence[float] = (-1000.0, 400.0),
        normalize: str = "window",
        random_flip: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest).expanduser().resolve()
        self.base_dir = self.manifest_path.parent
        self.patch_size = tuple(int(v) for v in patch_size)
        if len(self.patch_size) != 3 or any(v <= 0 for v in self.patch_size):
            raise ValueError("patch_size must contain three positive integers")
        self.hu_window = tuple(float(v) for v in hu_window)
        self.normalize = normalize
        self.random_flip = bool(random_flip)
        with self.manifest_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = self.required_columns - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
            self.rows: list[dict[str, str]] = list(reader)
        if not self.rows:
            raise ValueError(f"Manifest is empty: {self.manifest_path}")
        for row in self.rows:
            if row["label_type"].strip().lower() not in {"mask", "box"}:
                raise ValueError(f"label_type must be mask or box: {row}")
            domain = int(row["domain"])
            if domain < 0:
                raise ValueError("domain ids must be non-negative integers")

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.base_dir / path
        return str(path.resolve())

    @staticmethod
    def _spacing(row: dict[str, str]) -> np.ndarray:
        values = [row.get(f"spacing_{axis}", "") for axis in "zyx"]
        if all(values):
            return np.asarray([float(v) for v in values], dtype=np.float32)
        return np.ones(3, dtype=np.float32)

    def _augment_flip(
        self, image: np.ndarray, mask: np.ndarray, box: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        for axis in range(3):
            if np.random.random() < 0.5:
                image = np.flip(image, axis=axis)
                mask = np.flip(mask, axis=axis)
                low, high = float(box[axis]), float(box[axis + 3])
                box[axis], box[axis + 3] = 1.0 - high, 1.0 - low
        return image.copy(), mask.copy(), box

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        label_type = row["label_type"].strip().lower()
        image = load_volume(self._resolve(row["image"]))
        mask: np.ndarray | None = None
        if label_type == "mask":
            mask = load_volume(self._resolve(row["annotation"]))
            if mask.shape != image.shape:
                raise ValueError(f"Image/mask shape mismatch for row {index}")
            box = mask_to_box(mask)
        else:
            box = parse_box(row["annotation"], self.base_dir)

        start = lesion_crop_start(box, self.patch_size)
        image_patch = crop_volume(image, start, self.patch_size, pad_value=self.hu_window[0])
        if mask is None:
            mask_patch = np.zeros(self.patch_size, dtype=np.float32)
        else:
            mask_patch = crop_volume(mask, start, self.patch_size, pad_value=0.0)
            mask_patch = (mask_patch > 0).astype(np.float32)

        patch_size_array = np.asarray(self.patch_size, dtype=np.float32)
        patch_box = box.copy()
        patch_box[:3] -= start
        patch_box[3:] -= start
        patch_box[:3] = np.clip(patch_box[:3], 0, patch_size_array)
        patch_box[3:] = np.clip(patch_box[3:], 0, patch_size_array)
        patch_box[:3] /= patch_size_array
        patch_box[3:] /= patch_size_array

        image_patch = normalize_image(image_patch, self.normalize, self.hu_window)
        if self.random_flip:
            image_patch, mask_patch, patch_box = self._augment_flip(
                image_patch, mask_patch, patch_box
            )

        case_id = row.get("case_id") or f"case_{index:06d}"
        return {
            "image": torch.from_numpy(image_patch[None].copy()),
            "mask": torch.from_numpy(mask_patch[None].copy()),
            "box": torch.from_numpy(patch_box.copy()),
            "has_mask": torch.tensor(label_type == "mask", dtype=torch.bool),
            "has_box": torch.tensor(True, dtype=torch.bool),
            "domain": torch.tensor(int(row["domain"]), dtype=torch.long),
            "spacing": torch.from_numpy(self._spacing(row)),
            "case_id": case_id,
        }


class MixedSupervisionSampler(Sampler[int]):
    """Replacement sampler with an expected mask-to-box ratio.

    In distributed runs a deterministic global sample list is generated and
    sharded across ranks, so every worker sees the intended aggregate ratio.
    """

    def __init__(
        self,
        dataset: MixedSupervisionDataset,
        mask_fraction: float = 1.0 / 3.0,
        num_samples: int | None = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if not 0.0 <= mask_fraction <= 1.0:
            raise ValueError("mask_fraction must be between 0 and 1")
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        self.rank = int(rank)
        self.world_size = int(world_size)
        requested_samples = int(num_samples or len(dataset))
        self.samples_per_rank = math.ceil(requested_samples / self.world_size)
        self.total_size = self.samples_per_rank * self.world_size

        mask_indices = [
            i for i, row in enumerate(dataset.rows) if row["label_type"].lower() == "mask"
        ]
        box_indices = [
            i for i, row in enumerate(dataset.rows) if row["label_type"].lower() == "box"
        ]
        if not mask_indices or not box_indices:
            weights = torch.ones(len(dataset), dtype=torch.double)
        else:
            weights = torch.empty(len(dataset), dtype=torch.double)
            weights[mask_indices] = mask_fraction / len(mask_indices)
            weights[box_indices] = (1.0 - mask_fraction) / len(box_indices)
        self.weights = weights

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=generator
        ).tolist()
        return iter(indices[self.rank : self.total_size : self.world_size])

    def __len__(self) -> int:
        return self.samples_per_rank


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
