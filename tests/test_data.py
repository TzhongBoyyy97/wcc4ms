"""Official WCC4MS data-pipeline regression tests."""

import csv

import numpy as np

from wcc4ms.data import MixedSupervisionDataset


def test_manifest_dataset_routes_mask_and_box(tmp_path) -> None:
    image = np.full((40, 42, 44), -500, dtype=np.float32)
    mask = np.zeros_like(image)
    mask[15:22, 17:25, 18:28] = 1
    np.save(tmp_path / "image.npy", image)
    np.save(tmp_path / "mask.npy", mask)
    with (tmp_path / "train.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case_id", "image", "label_type", "annotation", "domain"))
        writer.writerow(("strong", "image.npy", "mask", "mask.npy", 0))
        writer.writerow(("weak", "image.npy", "box", "15,17,18,22,25,28", 1))

    dataset = MixedSupervisionDataset(str(tmp_path / "train.csv"), patch_size=(32, 32, 32))
    strong, weak = dataset[0], dataset[1]
    assert strong["image"].shape == (1, 32, 32, 32)
    assert strong["has_mask"].item() is True
    assert weak["has_mask"].item() is False
    assert weak["has_box"].item() is True
    assert np.all((weak["box"].numpy() >= 0) & (weak["box"].numpy() <= 1))
