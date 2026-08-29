"""Validate the Python environment and expected repository data layout.

Usage
-----
From the repository root:

    python -m src.validate_env
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "yaml",
    "torch",
    "tqdm",
    "pytest",
)

REQUIRED_DIRECTORIES = (
    "data/raw",
    "data/processed",
    "src/data",
    "src/preprocessing",
    "src/features",
    "src/models",
    "src/training",
    "src/evaluation",
    "src/rul",
    "src/decision",
    "experiments/configs",
    "experiments/results",
    "experiments/figures",
    "notebooks",
    "tests",
)


def check_python_version(min_major: int = 3, min_minor: int = 11) -> list[str]:
    """Return issues if the interpreter is older than the required version."""
    issues: list[str] = []
    major, minor = sys.version_info[:2]
    if (major, minor) < (min_major, min_minor):
        issues.append(
            f"Python {min_major}.{min_minor}+ required; found {major}.{minor}"
        )
    return issues


def check_packages(packages: tuple[str, ...] = REQUIRED_PACKAGES) -> list[str]:
    """Return issues for packages that cannot be imported."""
    issues: list[str] = []
    for name in packages:
        try:
            importlib.import_module(name)
        except ImportError:
            issues.append(f"Missing package: {name}")
    return issues


def check_directories(
    root: Path = PROJECT_ROOT,
    directories: tuple[str, ...] = REQUIRED_DIRECTORIES,
) -> list[str]:
    """Return issues for missing expected project directories."""
    issues: list[str] = []
    for relative in directories:
        path = root / relative
        if not path.is_dir():
            issues.append(f"Missing directory: {relative}")
    return issues


def check_default_config(root: Path = PROJECT_ROOT) -> list[str]:
    """Return issues if the default experiment config is missing."""
    config_path = root / "experiments" / "configs" / "default.yaml"
    if not config_path.is_file():
        return [f"Missing default config: {config_path.relative_to(root)}"]
    return []


def validate(root: Path = PROJECT_ROOT) -> list[str]:
    """Run all environment and layout checks; return a list of issues."""
    issues: list[str] = []
    issues.extend(check_python_version())
    issues.extend(check_packages())
    issues.extend(check_directories(root=root))
    issues.extend(check_default_config(root=root))
    return issues


def main() -> int:
    print("Validating environment and repository layout...")
    print(f"  Project root : {PROJECT_ROOT}")
    print(f"  Python       : {sys.version.split()[0]}")
    print()

    issues = validate()
    if issues:
        print("Validation FAILED:")
        for issue in issues:
            print(f"  - {issue}")
        return 1

    print("Validation OK:")
    print("  - Python version meets requirement (3.11+)")
    print("  - Required packages are importable")
    print("  - Expected directories are present")
    print("  - Default experiment config is present")
    print()
    print("Note: No dataset content is validated yet; data/raw may be empty.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
