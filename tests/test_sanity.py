"""Basic sanity tests for repository initialization."""

from pathlib import Path

from src import __version__
from src.config import DEFAULT_CONFIG_PATH, load_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_package_version():
    """Package version string is defined for the initial release."""
    assert __version__ == "0.1.0"


def test_default_config_loads():
    """Default YAML config exists and loads as a non-empty mapping."""
    assert DEFAULT_CONFIG_PATH.is_file()
    cfg = load_config()
    assert isinstance(cfg, dict)
    assert cfg["project"]["name"] == "bearing-maintenance-decision-support"
    assert "decision" in cfg
    assert cfg["decision"]["objective"] == "minimize_expected_total_operational_cost"


def test_core_pipeline_stages_present():
    """Config encodes the core research pipeline stages."""
    cfg = load_config()
    stages = cfg["pipeline"]["stages"]
    expected = [
        "vibration_signal",
        "health_failure_prediction",
        "rul_failure_risk",
        "maintenance_timing_evaluation",
        "expected_cost",
        "optimal_maintenance_decision",
    ]
    assert stages == expected


def test_required_directories_exist():
    """Repository layout matches the declared structure."""
    required = [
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
    ]
    missing = [rel for rel in required if not (PROJECT_ROOT / rel).is_dir()]
    assert missing == [], f"Missing directories: {missing}"
