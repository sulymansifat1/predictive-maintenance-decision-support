"""Unified, modular, and leakage-safe end-to-end Predictive Maintenance Decision Support Pipeline.

This module integrates feature extraction, health indicator construction (HI-B),
LSTM-based RUL prediction, empirical residual uncertainty quantification,
failure-risk estimation, and risk-aware expected-cost maintenance decision support.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.decision.cost_model import SCENARIOS, CostParameters
from src.decision.decision_engine import DecisionOutput, MaintenanceDecisionEngine
from src.decision.risk_model import EmpiricalRiskModel, UncertaintyInterval
from src.features.extract_pronostia_features import list_acc_files_sorted, load_acceleration_csv
from src.features.vibration_features import compute_channel_features, prefix_features
from src.models.lstm_rul import LSTMRegressor, LSTMRULModel
from src.models.sequences import build_bearing_sequences, build_multi_bearing_sequences
from src.rul.health_indicator import (
    DEFAULT_INCREASING_FEATURES,
    HIFitState,
    fit_health_indicators,
    transform_health_indicators,
)
from src.rul.scaling import BearingFeatureScaler

DEFAULT_SELECTED_FEATURES = [
    "horizontal_kurtosis",
    "horizontal_peak",
    "horizontal_peak_to_peak",
    "vertical_kurtosis",
    "vertical_peak_to_peak",
    "horizontal_rms",
]

DEFAULT_SEQUENCE_WINDOW = 60
DEFAULT_SAMPLING_RATE_HZ = 25600


@dataclass
class PipelineInferenceResult:
    """Detailed output record for a single measurement timestamp."""

    measurement_index: int
    elapsed_seconds: float
    health_score: float
    predicted_rul_seconds: float
    uncertainty: UncertaintyInterval
    failure_risk_60m: float
    decision: DecisionOutput


class PredictiveMaintenancePipeline:
    """Integrated, leakage-safe Predictive Maintenance Decision Support Pipeline."""

    def __init__(
        self,
        selected_features: list[str] | None = None,
        sequence_window: int = DEFAULT_SEQUENCE_WINDOW,
        scaler: BearingFeatureScaler | None = None,
        hi_state: HIFitState | None = None,
        model: LSTMRULModel | None = None,
        risk_model: EmpiricalRiskModel | None = None,
        cost_params: CostParameters | None = None,
        random_seed: int = 42,
    ):
        self.selected_features = list(selected_features or DEFAULT_SELECTED_FEATURES)
        self.sequence_window = sequence_window
        self.scaler = scaler or BearingFeatureScaler(
            feature_columns=self.selected_features,
            method="robust",
        )
        self.hi_state = hi_state
        self.model = model or LSTMRULModel(
            window=self.sequence_window,
            hidden_size=64,
            num_layers=2,
            lr=1e-3,
            batch_size=32,
            max_epochs=100,
            patience=15,
            seed=random_seed,
        )
        self.risk_model = risk_model
        self.cost_params = cost_params or SCENARIOS["Medium_Consequence"]
        self.decision_engine = (
            MaintenanceDecisionEngine(self.cost_params, self.risk_model)
            if self.risk_model is not None
            else None
        )
        self.random_seed = random_seed

    # -------------------------------------------------------------------------
    # 1. Feature Extraction Stage
    # -------------------------------------------------------------------------
    def extract_features_from_directory(
        self,
        bearing_dir: Path | str,
        bearing_id: str | None = None,
        sampling_rate_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    ) -> pd.DataFrame:
        """Extract vibration features from raw acc_XXXXX.csv files in a bearing folder."""
        bearing_path = Path(bearing_dir)
        if not bearing_path.is_dir():
            raise NotADirectoryError(f"Bearing directory not found: {bearing_path}")

        b_id = bearing_id or bearing_path.name
        csv_files = list_acc_files_sorted(bearing_path)
        if not csv_files:
            raise FileNotFoundError(f"No acc_*.csv files found in {bearing_path}")

        rows: list[dict[str, Any]] = []
        for seq_idx, (meas_idx, fpath) in enumerate(csv_files, start=1):
            try:
                horiz_raw, vert_raw, _ = load_acceleration_csv(fpath)
            except Exception as exc:
                raise ValueError(f"Failed to read acceleration file {fpath}: {exc}") from exc

            h_feats = prefix_features(compute_channel_features(horiz_raw), "horizontal_")
            v_feats = prefix_features(compute_channel_features(vert_raw), "vertical_")

            row_data: dict[str, Any] = {
                "bearing_id": b_id,
                "measurement_index": meas_idx,
                "sequence_index": seq_idx,
                "elapsed_seconds": (seq_idx - 1) * 10.0,
            }
            row_data.update(h_feats)
            row_data.update(v_feats)
            rows.append(row_data)

        df = pd.DataFrame(rows)
        return df

    # -------------------------------------------------------------------------
    # 2. Preprocessing & Health Indicator Stage
    # -------------------------------------------------------------------------
    def preprocess_features(
        self,
        features_df: pd.DataFrame,
        is_training: bool = False,
    ) -> pd.DataFrame:
        """Apply feature scaling and compute training-safe HI-B."""
        df = features_df.copy()

        # Fit or apply HI-B transformation
        if is_training or self.hi_state is None:
            train_bearings = list(df["bearing_id"].unique())
            self.hi_state = fit_health_indicators(
                df,
                train_bearings=train_bearings,
                feature_columns=self.selected_features,
            )

        hi_transformed = transform_health_indicators(df, self.hi_state)
        df["hi_b"] = hi_transformed["candidate_HI_B"]

        if is_training:
            scaled_df = self.scaler.fit_transform(df)
        else:
            scaled_df = self.scaler.transform(df)

        scaled_df["hi_b"] = df["hi_b"]
        return scaled_df

    # -------------------------------------------------------------------------
    # 3. Model Training & Residual Error Registration
    # -------------------------------------------------------------------------
    def fit(
        self,
        train_features_df: pd.DataFrame,
        target_col: str = "rul_seconds",
        val_features_df: pd.DataFrame | None = None,
    ) -> "PredictiveMaintenancePipeline":
        """Fit scaler, train LSTM model on sequences, and register empirical training residuals."""
        # 1. Fit scaler and compute HI-B
        pre_train = self.preprocess_features(train_features_df, is_training=True)

        feature_cols = self.selected_features + ["hi_b"]
        batch_train = build_multi_bearing_sequences(
            pre_train,
            feature_cols=feature_cols,
            target_col=target_col,
            window=self.sequence_window,
            bearing_col="bearing_id",
        )
        X_train, y_train = batch_train.X, batch_train.y

        X_val, y_val = None, None
        if val_features_df is not None:
            pre_val = self.preprocess_features(val_features_df, is_training=False)
            batch_val = build_multi_bearing_sequences(
                pre_val,
                feature_cols=feature_cols,
                target_col=target_col,
                window=self.sequence_window,
                bearing_col="bearing_id",
            )
            X_val, y_val = batch_val.X, batch_val.y

        # 2. Fit LSTM
        self.model.fit(X_train, y_train, X_val=X_val, y_val=y_val)

        # 3. Compute training residuals for empirical uncertainty & risk
        train_preds = self.model.predict(X_train)
        training_errors = train_preds - y_train
        self.risk_model = EmpiricalRiskModel(training_errors)
        self.decision_engine = MaintenanceDecisionEngine(self.cost_params, self.risk_model)

        return self

    # -------------------------------------------------------------------------
    # 4. Inference & Decision Generation
    # -------------------------------------------------------------------------
    def predict_bearing(
        self,
        preprocessed_df: pd.DataFrame,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Generate RUL predictions and full decision-support trace for a preprocessed bearing."""
        if self.model is None or self.risk_model is None or self.decision_engine is None:
            raise RuntimeError("Pipeline must be fitted or loaded with weights before inference.")

        df_in = preprocessed_df.copy()
        if "_dummy_target" not in df_in.columns:
            df_in["_dummy_target"] = 0.0

        feature_cols = self.selected_features + ["hi_b"]
        batch_seq = build_multi_bearing_sequences(
            df_in,
            feature_cols=feature_cols,
            target_col="_dummy_target",
            window=self.sequence_window,
            bearing_col="bearing_id",
        )

        X_seq = batch_seq.X
        if len(X_seq) == 0:
            return np.zeros(0), pd.DataFrame()

        predictions = self.model.predict(X_seq)

        records: list[dict[str, Any]] = []
        for i, pred_s in enumerate(predictions):
            m_idx = int(batch_seq.measurement_index[i])
            el_s = float(batch_seq.elapsed_seconds[i])
            b_id = str(batch_seq.bearing_id[i])
            hi_val = float(df_in.loc[(df_in["bearing_id"] == b_id) & (df_in["measurement_index"] == m_idx), "hi_b"].iloc[0])

            unc = self.risk_model.compute_uncertainty_interval(pred_s)
            p_risk_60m = self.risk_model.estimate_failure_probability(pred_s, horizon_seconds=3600.0)
            dec_out = self.decision_engine.evaluate(pred_s)

            records.append(
                {
                    "bearing_id": b_id,
                    "measurement_index": m_idx,
                    "elapsed_seconds": el_s,
                    "health_score": hi_val,
                    "predicted_rul_seconds": pred_s,
                    "predicted_rul_minutes": pred_s / 60.0,
                    "predicted_rul_hours": pred_s / 3600.0,
                    "uncertainty_lower_80": unc.lower_80,
                    "uncertainty_upper_80": unc.upper_80,
                    "uncertainty_lower_90": unc.lower_90,
                    "uncertainty_upper_90": unc.upper_90,
                    "uncertainty_lower_95": unc.lower_95,
                    "uncertainty_upper_95": unc.upper_95,
                    "failure_risk_60m": p_risk_60m,
                    "recommended_action": dec_out.recommended_action,
                    "recommended_maintenance_seconds": dec_out.recommended_maintenance_seconds,
                    "expected_cost_at_recommendation": dec_out.expected_total_cost,
                    "cost_maintain_now": next((a.expected_total_cost for a in dec_out.all_candidate_actions if a.action == "Maintain_Now"), 0.0),
                    "cost_continue_operation": next((a.expected_total_cost for a in dec_out.all_candidate_actions if a.action == "Continue_Operation"), 0.0),
                }
            )

        res_df = pd.DataFrame(records)
        return predictions, res_df

    def process_raw_bearing(
        self,
        bearing_dir: Path | str,
        bearing_id: str | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Extract features, preprocess, predict RUL, and output decision trace for a raw bearing folder."""
        feat_df = self.extract_features_from_directory(bearing_dir, bearing_id=bearing_id)
        pre_df = self.preprocess_features(feat_df, is_training=False)
        _, decision_trace_df = self.predict_bearing(pre_df)
        return feat_df, decision_trace_df

    # -------------------------------------------------------------------------
    # 5. Serialization & Artifact Freeze
    # -------------------------------------------------------------------------
    def save_artifact(self, directory: Path | str) -> None:
        """Save the complete frozen model artifact to disk."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Model weights
        if self.model is not None and self.model.model is not None:
            torch.save(self.model.model.state_dict(), out_dir / "model_weights.pt")

        # 2. Architecture & Pipeline config
        model_cfg = self.model.config() if self.model is not None else {}
        pipe_cfg = {
            "selected_features": self.selected_features,
            "sequence_window": self.sequence_window,
            "random_seed": self.random_seed,
            "model_config": model_cfg,
            "cost_parameters": asdict(self.cost_params),
        }
        with open(out_dir / "pipeline_config.json", "w", encoding="utf-8") as f:
            json.dump(pipe_cfg, f, indent=2)

        # 3. Scaler state
        raw_s = getattr(self.scaler, "_scaler", None)
        scaler_state = {
            "feature_columns": list(self.scaler.feature_columns),
            "method": self.scaler.method,
            "center": raw_s.center_.tolist() if hasattr(raw_s, "center_") and raw_s.center_ is not None else None,
            "scale": raw_s.scale_.tolist() if hasattr(raw_s, "scale_") and raw_s.scale_ is not None else None,
        }
        with open(out_dir / "scaler_state.json", "w", encoding="utf-8") as f:
            json.dump(scaler_state, f, indent=2)

        # 4. HI state
        if self.hi_state is not None:
            hi_raw_s = getattr(self.hi_state.scaler, "_scaler", None)
            hi_dict = {
                "feature_columns": list(self.hi_state.feature_columns),
                "increasing_features": list(self.hi_state.increasing_features),
                "train_bearings": list(self.hi_state.train_bearings),
                "scaler_method": self.hi_state.scaler_method,
                "hi_a_q_low": self.hi_state.hi_a_q_low,
                "hi_a_q_high": self.hi_state.hi_a_q_high,
                "hi_c_q_low": self.hi_state.hi_c_q_low,
                "hi_c_q_high": self.hi_state.hi_c_q_high,
                "hi_c_weights": self.hi_state.hi_c_weights.tolist(),
                "hi_scaler_center": hi_raw_s.center_.tolist() if hasattr(hi_raw_s, "center_") and hi_raw_s.center_ is not None else None,
                "hi_scaler_scale": hi_raw_s.scale_.tolist() if hasattr(hi_raw_s, "scale_") and hi_raw_s.scale_ is not None else None,
            }
            with open(out_dir / "hi_state.json", "w", encoding="utf-8") as f:
                json.dump(hi_dict, f, indent=2)

            # Save empirical references
            np.savez(out_dir / "hi_b_references.npz", **self.hi_state.hi_b_references)

        # 5. Risk model empirical residuals
        if self.risk_model is not None:
            np.save(out_dir / "empirical_training_residuals.npy", self.risk_model.errors)

    @classmethod
    def load_artifact(cls, directory: Path | str) -> "PredictiveMaintenancePipeline":
        """Load a frozen model artifact from disk."""
        in_dir = Path(directory)
        if not in_dir.is_dir():
            raise NotADirectoryError(f"Artifact directory not found: {in_dir}")

        with open(in_dir / "pipeline_config.json", "r", encoding="utf-8") as f:
            pipe_cfg = json.load(f)

        with open(in_dir / "scaler_state.json", "r", encoding="utf-8") as f:
            scaler_state = json.load(f)

        cost_dict = pipe_cfg["cost_parameters"]
        cost_params = CostParameters(**cost_dict)

        scaler = BearingFeatureScaler(
            feature_columns=scaler_state["feature_columns"],
            method=scaler_state.get("method", "robust"),
        )
        if scaler_state.get("center") is not None and scaler_state.get("scale") is not None:
            raw_s = scaler._make_scaler()
            raw_s.center_ = np.array(scaler_state["center"], dtype=float)
            raw_s.scale_ = np.array(scaler_state["scale"], dtype=float)
            scaler._scaler = raw_s
            scaler._is_fitted = True

        # Load HI state
        hi_state = None
        hi_state_file = in_dir / "hi_state.json"
        hi_ref_file = in_dir / "hi_b_references.npz"
        if hi_state_file.is_file() and hi_ref_file.is_file():
            with open(hi_state_file, "r", encoding="utf-8") as f:
                hi_dict = json.load(f)
            ref_npz = np.load(hi_ref_file)
            refs = {k: ref_npz[k] for k in ref_npz.files}

            hi_scaler = BearingFeatureScaler(
                feature_columns=hi_dict["feature_columns"],
                method=hi_dict["scaler_method"],
            )
            if hi_dict.get("hi_scaler_center") is not None and hi_dict.get("hi_scaler_scale") is not None:
                hi_raw_s = hi_scaler._make_scaler()
                hi_raw_s.center_ = np.array(hi_dict["hi_scaler_center"], dtype=float)
                hi_raw_s.scale_ = np.array(hi_dict["hi_scaler_scale"], dtype=float)
                hi_scaler._scaler = hi_raw_s
                hi_scaler._is_fitted = True

            hi_state = HIFitState(
                feature_columns=tuple(hi_dict["feature_columns"]),
                increasing_features=tuple(hi_dict["increasing_features"]),
                train_bearings=tuple(hi_dict["train_bearings"]),
                scaler_method=hi_dict["scaler_method"],
                scaler=hi_scaler,
                hi_a_q_low=hi_dict["hi_a_q_low"],
                hi_a_q_high=hi_dict["hi_a_q_high"],
                hi_b_references=refs,
                hi_c_weights=np.array(hi_dict["hi_c_weights"], dtype=float),
                hi_c_q_low=hi_dict["hi_c_q_low"],
                hi_c_q_high=hi_dict["hi_c_q_high"],
            )

        m_cfg = pipe_cfg["model_config"]
        model = LSTMRULModel(
            window=m_cfg.get("window", pipe_cfg["sequence_window"]),
            hidden_size=m_cfg.get("hidden_size", 64),
            num_layers=m_cfg.get("num_layers", 2),
            lr=m_cfg.get("lr", 1e-3),
            batch_size=m_cfg.get("batch_size", 32),
            seed=pipe_cfg.get("random_seed", 42),
        )

        # Load weights
        weights_path = in_dir / "model_weights.pt"
        if weights_path.is_file():
            n_feats = len(pipe_cfg["selected_features"]) + 1  # features + hi_b
            model.model = LSTMRegressor(
                n_features=n_feats,
                hidden_size=model.hidden_size,
                num_layers=model.num_layers,
            )
            state_dict = torch.load(weights_path, map_location="cpu")
            model.model.load_state_dict(state_dict)
            model.model.eval()

        # Load residuals
        residuals_path = in_dir / "empirical_training_residuals.npy"
        risk_model = None
        if residuals_path.is_file():
            res_arr = np.load(residuals_path)
            risk_model = EmpiricalRiskModel(res_arr)

        pipeline = cls(
            selected_features=pipe_cfg["selected_features"],
            sequence_window=pipe_cfg["sequence_window"],
            scaler=scaler,
            hi_state=hi_state,
            model=model,
            risk_model=risk_model,
            cost_params=cost_params,
            random_seed=pipe_cfg["random_seed"],
        )
        return pipeline
