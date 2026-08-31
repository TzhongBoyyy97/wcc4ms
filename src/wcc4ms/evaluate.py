"""Official WCC4MS checkpoint evaluation entry point."""

import argparse
import json

from torch.utils.data import DataLoader

from .config import load_config, resolve_project_path
from .data import MixedSupervisionDataset
from .engine import evaluate_segmentation
from .model import WCC4MS
from .utils import choose_device, load_model_weights, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate WCC4MS")
    parser.add_argument("--config", default="configs/wcc4ms_unet.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--view", choices=("original", "smooth", "sharp", "mean"), default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config.get("seed", 42)))
    device = choose_device(args.device)
    data_config = config["data"]
    manifest = args.manifest or data_config["val_manifest"]
    dataset = MixedSupervisionDataset(
        resolve_project_path(config, manifest),
        patch_size=data_config.get("patch_size", (96, 96, 96)),
        hu_window=data_config.get("hu_window", (-1000.0, 400.0)),
        normalize=data_config.get("normalize", "window"),
        random_flip=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model = WCC4MS(**config["model"]).to(device)
    load_model_weights(model, args.checkpoint, device)
    evaluation = config.get("evaluation", {})
    metrics = evaluate_segmentation(
        model,
        loader,
        device,
        threshold=float(evaluation.get("threshold", 0.5)),
        view=args.view or evaluation.get("inference_view", "original"),
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
