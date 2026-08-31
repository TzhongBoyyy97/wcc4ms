"""Configuration helpers for the official WCC4MS training pipeline."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise TypeError(f"Configuration must be a mapping: {config_path}")
    config["_config_path"] = str(config_path)
    return config


def resolve_project_path(config: dict[str, Any], value: str) -> str:
    """Resolve config paths from CWD first, then from the repository root."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return str(cwd_candidate.resolve())
    config_path = Path(config["_config_path"])
    project_root = (
        config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    )
    return str((project_root / path).resolve())


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if not key.startswith("_")}
