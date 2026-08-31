"""Official WCC4MS inference entry point for localized lesion candidates."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .data import crop_volume, load_volume, normalize_image
from .model import WCC4MS
from .utils import choose_device, load_model_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segment one lesion-centered patch")
    parser.add_argument("--config", default="configs/wcc4ms_unet.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="3D .npy/.npz/.nii[.gz] volume")
    parser.add_argument("--output", required=True, help="Output .npy path")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--center", nargs=3, type=float, metavar=("Z", "Y", "X"))
    location.add_argument(
        "--box", nargs=6, type=float, metavar=("Z1", "Y1", "X1", "Z2", "Y2", "X2")
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--view", choices=("original", "smooth", "sharp", "mean"), default="original"
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--probability", action="store_true", help="Save probabilities, not a mask")
    parser.add_argument(
        "--restore-full-volume",
        action="store_true",
        help="Paste the candidate prediction back into an array with the input shape",
    )
    return parser.parse_args()


def _paste_patch(patch: np.ndarray, output_shape: Sequence[int], start: np.ndarray) -> np.ndarray:
    output = np.zeros(output_shape, dtype=patch.dtype)
    output_shape_array = np.asarray(output_shape, dtype=np.int64)
    patch_shape = np.asarray(patch.shape, dtype=np.int64)
    output_low = np.maximum(start, 0)
    output_high = np.minimum(start + patch_shape, output_shape_array)
    patch_low = output_low - start
    patch_high = patch_low + (output_high - output_low)
    output_slices = tuple(slice(int(a), int(b)) for a, b in zip(output_low, output_high))
    patch_slices = tuple(slice(int(a), int(b)) for a, b in zip(patch_low, patch_high))
    output[output_slices] = patch[patch_slices]
    return output


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = choose_device(args.device)
    data_config = config["data"]
    patch_size = np.asarray(data_config.get("patch_size", (96, 96, 96)), dtype=np.int64)
    volume = load_volume(args.input)

    if args.box is not None:
        box = np.asarray(args.box, dtype=np.float32)
        center = 0.5 * (box[:3] + box[3:])
    elif args.center is not None:
        center = np.asarray(args.center, dtype=np.float32)
    elif tuple(volume.shape) == tuple(patch_size):
        center = 0.5 * patch_size
    else:
        raise ValueError("Provide --center or --box when the input is larger than one patch")
    start = np.floor(center - 0.5 * patch_size).astype(np.int64)
    hu_window = data_config.get("hu_window", (-1000.0, 400.0))
    patch = crop_volume(volume, start, patch_size, pad_value=float(hu_window[0]))
    patch = normalize_image(patch, data_config.get("normalize", "window"), hu_window)
    tensor = torch.from_numpy(patch[None, None]).to(device)

    model = WCC4MS(**config["model"]).to(device)
    load_model_weights(model, args.checkpoint, device)
    model.eval()
    probability = model.segmentation_probability(tensor, view=args.view)[0, 0].cpu().numpy()
    result = (
        probability.astype(np.float32)
        if args.probability
        else (probability >= args.threshold).astype(np.uint8)
    )
    if args.restore_full_volume:
        result = _paste_patch(result, volume.shape, start)

    output_path = Path(args.output)
    if output_path.suffix.lower() != ".npy":
        raise ValueError("Prediction output must use the .npy extension")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, result, allow_pickle=False)


if __name__ == "__main__":
    main()
