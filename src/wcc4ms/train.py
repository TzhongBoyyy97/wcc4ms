"""Official WCC4MS command-line training entry point."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .config import load_config, public_config, resolve_project_path
from .data import MixedSupervisionDataset, MixedSupervisionSampler, seed_worker
from .engine import evaluate_segmentation, train_one_epoch
from .losses import WCC4MSLoss
from .model import WCC4MS
from .utils import (
    choose_device,
    distributed_context,
    load_model_weights,
    save_checkpoint,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WCC4MS")
    parser.add_argument("--config", default="configs/wcc4ms_unet.yaml")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-manifest", default=None)
    parser.add_argument("--val-manifest", default=None)
    return parser.parse_args()


def build_optimizer(model, config):
    name = config.get("optimizer", "sgd").lower()
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=float(config["learning_rate"]),
            momentum=float(config.get("momentum", 0.9)),
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(config["learning_rate"]),
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    rank, world_size, local_rank = distributed_context()
    seed_everything(seed + rank)

    if world_size > 1 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = choose_device(args.device)

    data_config = config["data"]
    train_manifest = args.train_manifest or data_config["train_manifest"]
    val_manifest = args.val_manifest or data_config["val_manifest"]
    train_manifest = resolve_project_path(config, train_manifest)
    val_manifest = resolve_project_path(config, val_manifest)
    dataset_kwargs = {
        "patch_size": data_config.get("patch_size", (96, 96, 96)),
        "hu_window": data_config.get("hu_window", (-1000.0, 400.0)),
        "normalize": data_config.get("normalize", "window"),
    }
    train_dataset = MixedSupervisionDataset(
        train_manifest,
        random_flip=bool(data_config.get("random_flip", True)),
        **dataset_kwargs,
    )
    val_dataset = MixedSupervisionDataset(val_manifest, random_flip=False, **dataset_kwargs)
    train_sampler = MixedSupervisionSampler(
        train_dataset,
        mask_fraction=float(data_config.get("mask_fraction", 1.0 / 3.0)),
        num_samples=data_config.get("samples_per_epoch"),
        seed=seed,
        rank=rank,
        world_size=world_size,
    )
    workers = int(data_config.get("num_workers", 8))
    batch_size = int(config["training"].get("batch_size", 8))
    loader_kwargs = {
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    model = WCC4MS(**config["model"]).to(device)
    criterion = WCC4MSLoss(**config["loss"]).to(device)
    optimizer = build_optimizer(model, config["training"])
    epochs = int(config["training"].get("epochs", 80))
    scheduler_name = config["training"].get("scheduler", "cosine").lower()
    scheduler = None
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_name != "none":
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    amp_enabled = bool(config["training"].get("amp", True)) and device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    else:  # PyTorch 2.1 compatibility
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    starting_epoch = 0
    best_dice = float("-inf")
    if args.resume:
        checkpoint = load_model_weights(model, args.resume, device)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        starting_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_dice = float(checkpoint.get("best_dice", best_dice))

    if world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )

    output_value = args.output_dir or config["training"].get("output_dir", "runs/wcc4ms")
    output_dir = Path(resolve_project_path(config, output_value))
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "config.yaml").open("w", encoding="utf-8") as stream:
            yaml.safe_dump(public_config(config), stream, sort_keys=False)

    for epoch in range(starting_epoch, epochs):
        train_sampler.set_epoch(epoch)
        train_metrics = train_one_epoch(
            model,
            criterion,
            train_loader,
            optimizer,
            scaler,
            device,
            amp=amp_enabled,
            grad_clip_norm=config["training"].get("grad_clip_norm"),
        )
        if scheduler is not None:
            scheduler.step()
        if world_size > 1:
            torch.distributed.barrier()

        if rank == 0:
            evaluation = config.get("evaluation", {})
            val_metrics = evaluate_segmentation(
                model,
                val_loader,
                device,
                threshold=float(evaluation.get("threshold", 0.5)),
                view=evaluation.get("inference_view", "original"),
            )
            record = {
                "epoch": epoch + 1,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train": train_metrics,
                "validation": val_metrics,
            }
            print(json.dumps(record, ensure_ascii=False), flush=True)
            with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

            current_dice = float(val_metrics["dice"])
            if current_dice > best_dice:
                best_dice = current_dice
                save_checkpoint(
                    str(output_dir / "best.pt"),
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best_dice,
                    public_config(config),
                )
            save_checkpoint(
                str(output_dir / "last.pt"),
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_dice,
                public_config(config),
            )
            save_every = int(config["training"].get("save_every", 10))
            if save_every > 0 and (epoch + 1) % save_every == 0:
                save_checkpoint(
                    str(output_dir / f"epoch_{epoch + 1:03d}.pt"),
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best_dice,
                    public_config(config),
                )
        if world_size > 1:
            torch.distributed.barrier()

    if world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
