"""Autoencoder out-of-distribution (OOD) detector comparing flagged vs unflagged metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from lob_fpga_sim.model.train import compute_classification_metrics


class FeatureAutoencoder(nn.Module):
    """Compact MLP autoencoder for tabular LOB feature anomaly detection."""

    def __init__(self, in_features: int, bottleneck: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 12),
            nn.ReLU(),
            nn.Linear(12, bottleneck),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 12),
            nn.ReLU(),
            nn.Linear(12, in_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def run_anomaly_detection(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fp32_probs_val: np.ndarray,
    int_preds_val: np.ndarray,
    seed: int = 42,
    epochs: int = 10,
    ood_percentile: float = 95.0,
) -> dict[str, Any]:
    """Train autoencoder on X_train, flag OOD samples in X_val, and compare metrics."""
    torch.manual_seed(seed)
    mean = np.mean(X_train.astype(np.float32), axis=0, keepdims=True)
    std = np.std(X_train.astype(np.float32), axis=0, keepdims=True) + 1e-6

    X_tr_n = (X_train.astype(np.float32) - mean) / std
    X_va_n = (X_val.astype(np.float32) - mean) / std

    ae = FeatureAutoencoder(X_train.shape[1], bottleneck=4)
    opt = torch.optim.Adam(ae.parameters(), lr=0.003)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(X_tr_n))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=gen)

    ae.train()
    for _ in range(epochs):
        for (xb,) in loader:
            opt.zero_grad()
            recon = ae(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()

    ae.eval()
    with torch.no_grad():
        tr_recon = ae(torch.from_numpy(X_tr_n))
        tr_mse = torch.mean((tr_recon - torch.from_numpy(X_tr_n)) ** 2, dim=1).numpy()
        va_recon = ae(torch.from_numpy(X_va_n))
        va_mse = torch.mean((va_recon - torch.from_numpy(X_va_n)) ** 2, dim=1).numpy()

    thr = float(np.percentile(tr_mse, ood_percentile))
    flagged = va_mse > thr
    unflagged = ~flagged

    fp32_preds = np.argmax(fp32_probs_val, axis=1)

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"count": 0, "macro_f1": 0.0, "accuracy": 0.0, "fp32_int_agreement": 1.0}
        m = compute_classification_metrics(y_val[mask], fp32_probs_val[mask])
        agree = float(np.mean(fp32_preds[mask] == int_preds_val[mask]))
        return {
            "count": cnt,
            "frac": float(cnt / len(y_val)),
            "macro_f1": m.macro_f1,
            "accuracy": m.accuracy,
            "fp32_int_agreement": agree,
            "mean_recon_mse": float(np.mean(va_mse[mask])),
        }

    return {
        "threshold_percentile": ood_percentile,
        "mse_threshold": thr,
        "flagged_ood": _slice_stats(flagged),
        "unflagged_in_dist": _slice_stats(unflagged),
    }
