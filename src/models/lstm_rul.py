"""CPU-compatible LSTM RUL regressor (PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_SEED = 42


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 32, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


@dataclass
class LSTMRULModel:
    """Trainable LSTM wrapper with early stopping on training loss plateau."""

    name: str = "lstm"
    window: int = 30
    hidden_size: int = 32
    num_layers: int = 1
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 6
    seed: int = DEFAULT_SEED
    device: str = "cpu"
    model: LSTMRegressor | None = field(default=None, repr=False)
    history_: dict[str, list[float]] = field(default_factory=dict)

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "LSTMRULModel":
        """Fit on sequences X (n, window, features), y (n,).

        If X_val and y_val are provided (e.g. from an independent inner validation
        bearing), early stopping validates strictly on (X_val, y_val).
        """
        self._set_seed()
        if X.ndim != 3:
            raise ValueError(f"X must be 3D (n, window, features), got {X.shape}")
        n, w, f = X.shape
        if n == 0:
            raise ValueError("empty training sequences")
        self.window = w
        self.model = LSTMRegressor(n_features=f, hidden_size=self.hidden_size, num_layers=self.num_layers)
        self.model.to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        if X_val is not None and y_val is not None and len(X_val) > 0:
            train_ds = TensorDataset(
                torch.tensor(X, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32),
            )
            val_ds = TensorDataset(
                torch.tensor(X_val, dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.float32),
            )
            train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)
        else:
            # Fallback row-level split within provided training array
            rng = np.random.default_rng(self.seed)
            perm = rng.permutation(n)
            n_val = max(1, int(0.15 * n)) if n >= 20 else 0
            if n_val > 0:
                val_idx = perm[:n_val]
                tr_idx = perm[n_val:]
            else:
                val_idx = np.array([], dtype=int)
                tr_idx = perm

            def _loader(ii: np.ndarray, shuffle: bool) -> DataLoader:
                ds = TensorDataset(
                    torch.tensor(X[ii], dtype=torch.float32),
                    torch.tensor(y[ii], dtype=torch.float32),
                )
                return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle)

            train_loader = _loader(tr_idx, True)
            val_loader = _loader(val_idx, False) if n_val > 0 else None

        best_state: dict[str, Any] | None = None
        best_val = float("inf")
        bad = 0
        self.history_ = {"train_loss": [], "val_loss": []}


        for epoch in range(self.max_epochs):
            self.model.train()
            total, count = 0.0, 0
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(xb)
                count += len(xb)
            train_loss = total / max(count, 1)
            self.history_["train_loss"].append(train_loss)

            if val_loader is not None:
                self.model.eval()
                vtot, vcnt = 0.0, 0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(self.device)
                        yb = yb.to(self.device)
                        pred = self.model(xb)
                        loss = loss_fn(pred, yb)
                        vtot += float(loss.item()) * len(xb)
                        vcnt += len(xb)
                val_loss = vtot / max(vcnt, 1)
            else:
                val_loss = train_loss
            self.history_["val_loss"].append(val_loss)

            if val_loss + 1e-9 < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break

        if best_state is not None and self.model is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LSTM not fitted")
        self.model.eval()
        with torch.no_grad():
            xt = torch.tensor(X, dtype=torch.float32, device=self.device)
            # batch to avoid memory spikes
            outs = []
            bs = self.batch_size
            for i in range(0, len(xt), bs):
                outs.append(self.model(xt[i : i + bs]).cpu().numpy())
            pred = np.concatenate(outs, axis=0) if outs else np.zeros(0, dtype=float)
        return np.maximum(pred.astype(float), 0.0)

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "window": self.window,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "seed": self.seed,
            "device": self.device,
        }
