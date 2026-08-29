"""Unit and integration tests for STEP 8: Integrated Pipeline and External Evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.decision.cost_model import SCENARIOS, CostParameters
from src.features.extract_pronostia_features import load_acceleration_csv
from src.pipeline import (
    DEFAULT_SELECTED_FEATURES,
    DEFAULT_SEQUENCE_WINDOW,
    PredictiveMaintenancePipeline,
)


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def sample_features_df() -> pd.DataFrame:
    """Create synthetic multi-bearing features DataFrame for testing."""
    np.random.seed(42)
    rows = []
    for b_id in ["Bearing1_1", "Bearing1_2"]:
        for i in range(1, 80):
            row = {
                "bearing_id": b_id,
                "measurement_index": i,
                "sequence_index": i,
                "elapsed_seconds": (i - 1) * 10.0,
                "rul_seconds": max(0.0, (80 - i) * 10.0),
                "horizontal_kurtosis": 3.0 + (i / 80.0) * 5.0 + np.random.normal(0, 0.1),
                "horizontal_peak": 1.0 + (i / 80.0) * 3.0 + np.random.normal(0, 0.05),
                "horizontal_peak_to_peak": 2.0 + (i / 80.0) * 6.0 + np.random.normal(0, 0.1),
                "vertical_kurtosis": 3.0 + (i / 80.0) * 4.0 + np.random.normal(0, 0.1),
                "vertical_peak_to_peak": 1.5 + (i / 80.0) * 5.0 + np.random.normal(0, 0.1),
                "horizontal_rms": 0.5 + (i / 80.0) * 2.0 + np.random.normal(0, 0.02),
            }
            rows.append(row)
    return pd.DataFrame(rows)


class TestPipelineIntegration:
    """Verify end-to-end functionality of PredictiveMaintenancePipeline."""

    def test_pipeline_instantiation_defaults(self):
        pipeline = PredictiveMaintenancePipeline()
        assert pipeline.selected_features == DEFAULT_SELECTED_FEATURES
        assert pipeline.sequence_window == DEFAULT_SEQUENCE_WINDOW
        assert pipeline.cost_params.scenario_name == "Medium_Consequence"

    def test_pipeline_fit_and_inference(self, sample_features_df: pd.DataFrame):
        pipeline = PredictiveMaintenancePipeline(
            selected_features=DEFAULT_SELECTED_FEATURES,
            sequence_window=20,
            random_seed=42,
        )
        pipeline.fit(sample_features_df, target_col="rul_seconds")

        assert pipeline.hi_state is not None
        assert pipeline.scaler.is_fitted
        assert pipeline.risk_model is not None
        assert pipeline.decision_engine is not None

        # Preprocess test bearing and predict
        test_bearing_df = sample_features_df[sample_features_df["bearing_id"] == "Bearing1_1"].copy()
        pre_df = pipeline.preprocess_features(test_bearing_df, is_training=False)
        assert "hi_b" in pre_df.columns

        preds, trace_df = pipeline.predict_bearing(pre_df)
        assert len(preds) == len(test_bearing_df) - pipeline.sequence_window + 1
        assert len(trace_df) == len(preds)
        assert "recommended_action" in trace_df.columns
        assert "predicted_rul_seconds" in trace_df.columns
        assert "failure_risk_60m" in trace_df.columns
        assert "uncertainty_lower_90" in trace_df.columns

    def test_model_artifact_save_and_load(self, sample_features_df: pd.DataFrame, tmp_path: Path):
        pipeline = PredictiveMaintenancePipeline(
            selected_features=DEFAULT_SELECTED_FEATURES,
            sequence_window=20,
            random_seed=42,
        )
        pipeline.fit(sample_features_df, target_col="rul_seconds")

        # Save artifact
        save_dir = tmp_path / "model_artifact"
        pipeline.save_artifact(save_dir)

        assert (save_dir / "pipeline_config.json").is_file()
        assert (save_dir / "scaler_state.json").is_file()
        assert (save_dir / "hi_state.json").is_file()
        assert (save_dir / "hi_b_references.npz").is_file()
        assert (save_dir / "model_weights.pt").is_file()
        assert (save_dir / "empirical_training_residuals.npy").is_file()

        # Load artifact into fresh pipeline
        loaded_pipeline = PredictiveMaintenancePipeline.load_artifact(save_dir)
        assert loaded_pipeline.selected_features == pipeline.selected_features
        assert loaded_pipeline.sequence_window == pipeline.sequence_window
        assert loaded_pipeline.scaler.is_fitted
        assert loaded_pipeline.hi_state is not None
        assert loaded_pipeline.risk_model is not None

        # Check deterministic equality of predictions
        test_bearing_df = sample_features_df[sample_features_df["bearing_id"] == "Bearing1_2"].copy()
        pre1 = pipeline.preprocess_features(test_bearing_df, is_training=False)
        pre2 = loaded_pipeline.preprocess_features(test_bearing_df, is_training=False)
        np.testing.assert_allclose(pre1["hi_b"].to_numpy(), pre2["hi_b"].to_numpy(), rtol=1e-5)

        preds1, trace1 = pipeline.predict_bearing(pre1)
        preds2, trace2 = loaded_pipeline.predict_bearing(pre2)
        np.testing.assert_allclose(preds1, preds2, rtol=1e-4, atol=1e-4)
        assert trace1["recommended_action"].tolist() == trace2["recommended_action"].tolist()


class TestDataQuarantineAndIntegrity:
    """Verify data quarantine invariants and robust delimiter handling."""

    def test_development_dataset_contains_only_learning_set(self, project_root: Path):
        dev_file = project_root / "experiments" / "results" / "rul" / "pronostia_learning_rul_dataset.csv"
        assert dev_file.is_file(), f"Missing development dataset: {dev_file}"
        df = pd.read_csv(dev_file)
        unique_bearings = sorted(df["bearing_id"].unique())
        expected_learning_bearings = [
            "Bearing1_1", "Bearing1_2",
            "Bearing2_1", "Bearing2_2",
            "Bearing3_1", "Bearing3_2",
        ]
        assert unique_bearings == expected_learning_bearings, (
            f"Leakage detected! Development dataset contains non-learning bearings: {unique_bearings}"
        )

    def test_external_features_contain_11_bearings(self, project_root: Path):
        ext_file = project_root / "experiments" / "results" / "integration" / "external_evaluation" / "pronostia_full_test_features.csv"
        assert ext_file.is_file(), f"Missing external features: {ext_file}"
        df = pd.read_csv(ext_file)
        unique_bearings = sorted(df["bearing_id"].unique())
        expected_ext = [
            "Bearing1_3", "Bearing1_4", "Bearing1_5", "Bearing1_6", "Bearing1_7",
            "Bearing2_3", "Bearing2_4", "Bearing2_5", "Bearing2_6", "Bearing2_7",
            "Bearing3_3",
        ]
        assert unique_bearings == expected_ext
        assert len(df) == 17355

    def test_semicolon_and_comma_delimiter_loading(self, tmp_path: Path):
        # Create a comma-separated acceleration CSV
        csv_comma = tmp_path / "acc_00001.csv"
        csv_comma.write_text(
            "9,42,10,123456,-0.123,0.456\n9,42,10,123500,-0.120,0.460\n",
            encoding="utf-8",
        )
        h1, v1, meta1 = load_acceleration_csv(csv_comma)
        assert len(h1) == 2
        assert len(v1) == 2

        # Create a semicolon-separated acceleration CSV
        csv_semi = tmp_path / "acc_00002.csv"
        csv_semi.write_text(
            "9;42;10;123456;-0.123;0.456\n9;42;10;123500;-0.120;0.460\n",
            encoding="utf-8",
        )
        h2, v2, meta2 = load_acceleration_csv(csv_semi)
        assert len(h2) == 2
        assert len(v2) == 2
        np.testing.assert_allclose(h1, h2)
        np.testing.assert_allclose(v1, v2)


class TestDashboardContractAndArtifacts:
    """Verify frontend data contracts and frozen artifact schemas."""

    def test_dashboard_data_contract_json(self, project_root: Path):
        contract_file = project_root / "experiments" / "results" / "integration" / "dashboard_data_contract.json"
        assert contract_file.is_file()
        with open(contract_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "version" in data
        assert "title" in data
        assert "example" in data
        ex = data["example"]
        assert "bearing_id" in ex
        assert "predicted_rul_minutes" in ex
        assert "uncertainty_intervals" in ex
        assert "recommended_action" in ex

    def test_frozen_model_artifact_integrity(self, project_root: Path):
        art_dir = project_root / "experiments" / "results" / "integration" / "model_artifact"
        assert art_dir.is_dir()
        pipeline = PredictiveMaintenancePipeline.load_artifact(art_dir)
        assert pipeline.model is not None
        assert pipeline.scaler.is_fitted
        assert pipeline.hi_state is not None
        assert pipeline.risk_model is not None
