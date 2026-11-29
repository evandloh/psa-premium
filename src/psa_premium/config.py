"""Locate the project folders and load the YAML config files.

All paths are resolved relative to the project root (the folder holding
config/). That way scripts, tests and the notebook behave the same no matter
which directory they are launched from.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml


def find_project_root(start: Path | None = None) -> Path:
    """Walk upward from `start` until a folder containing config/settings.yaml is found.

    Why: the notebook runs from notebooks/, scripts from the root, and the
    package from site-packages after `pip install -e .`. Searching upward
    (plus an env var override) finds the same root in all three cases.
    """
    env_root = os.environ.get("PSA_PREMIUM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    candidates = [start or Path.cwd(), Path(__file__).resolve()]
    for base in candidates:
        for folder in [base, *base.parents]:
            if (folder / "config" / "settings.yaml").exists():
                return folder
    raise FileNotFoundError("Could not find project root (a folder with config/settings.yaml).")


def load_yaml(path: Path) -> dict[str, Any]:
    """Read one YAML file into a dict (an empty file gives {})."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings(root: Path | None = None) -> dict[str, Any]:
    """Load config/settings.yaml."""
    root = root or find_project_root()
    return load_yaml(root / "config" / "settings.yaml")


def load_costs(root: Path | None = None) -> dict[str, Any]:
    """Load config/costs.yaml (fees and EV-model judgment calls)."""
    root = root or find_project_root()
    return load_yaml(root / "config" / "costs.yaml")


def setup_logging(level: int = logging.INFO) -> None:
    """Send pipeline logs to the console with timestamps.

    Why logging instead of print: log levels let us turn detail up or down,
    and every message carries the module it came from.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
