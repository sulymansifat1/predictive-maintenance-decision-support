"""Configuration loading utilities for experiment YAML files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Repository root: .../bearing-maintenance-decision-support
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "experiments" / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML experiment configuration.

    Parameters
    ----------
    path:
        Path to a YAML config file. If ``None``, loads the default config
        at ``experiments/configs/default.yaml``.

    Returns
    -------
    dict
        Parsed configuration mapping.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    ValueError
        If the YAML root is not a mapping.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Config root must be a mapping, got {type(data).__name__}: {config_path}"
        )
    return data
