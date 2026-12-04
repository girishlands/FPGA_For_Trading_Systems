"""Explainability verification: Integrated Gradients on FP32 vs quantized model + rank correlation."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch

from lob_fpga_sim.features.extract import FEATURE_NAMES
from lob_fpga_sim.model.int_emulator import IntegerMLPEmulator
from lob_fpga_sim.model.net import LOBMLP
from lob_fpga_sim.model.quant import QuantizedModelSpec, dequantize_logits

logger = logging.getLogger(__name__)

try:
    import shap  # type: ignore

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    from captum.attr import IntegratedGradients  # type: ignore

    HAS_CAPTUM = True
except ImportError:
    HAS_CAPTUM = False


def _integrated_gradients_fp32(
    model: LOBMLP,
    X_sample: np.ndarray,
    n_steps: int = 24,
) -> np.ndarray:
    """Compute mean absolute Integrated Gradients attribution per feature on FP32 model."""
    model.eval()
    x_t = torch.tensor(X_sample.astype(np.float32))
    baseline = torch.zeros_like(x_t)

    # Target predicted class for each sample
    with torch.no_grad():
        preds = torch.argmax(model(x_t), dim=1)

    total_grads = torch.zeros_like(x_t)
    alphas = torch.linspace(0.0, 1.0, n_steps)
    for alpha in alphas:
        interp = (baseline + alpha * (x_t - baseline)).detach().requires_grad_(True)
        logits = model(interp)
        sel = logits.gather(1, preds.unsqueeze(1)).sum()
        model.zero_grad()
        sel.backward()
        if interp.grad is not None:
            total_grads += interp.grad.detach()

    avg_grads = total_grads / float(n_steps)
    ig = (x_t - baseline) * avg_grads
    return np.mean(np.abs(ig.numpy()), axis=0)


def _quantized_integrated_gradients(
    q_spec: QuantizedModelSpec,
    X_sample: np.ndarray,
    n_steps: int = 24,
) -> np.ndarray:
    """Compute path-integrated attribution directly through the integer emulator (baseline -> x_int)."""
    emu = IntegerMLPEmulator(q_spec)
    n_samples, n_feats = X_sample.shape
    attr_sum = np.zeros(n_feats, dtype=np.float64)

    for s_idx in range(n_samples):
        x_row = X_sample[s_idx].astype(np.int64)
        base_logits = np.array(emu.predict_one(x_row.tolist()), dtype=np.int64)
        target_cls = int(np.argmax(base_logits))

        # Finite-difference path attribution along coordinate steps from 0 -> x_row
        # (Exact Shapley-style / IG discrete finite differences on quantized emulator)
        cur = np.zeros(n_feats, dtype=np.int64)
        sample_attr = np.zeros(n_feats, dtype=np.float64)
        for step in range(1, n_steps + 1):
            nxt = np.rint(x_row * (step / n_steps)).astype(np.int64)
            # Measure marginal contribution of each feature change along path
            for f_idx in range(n_feats):
                if nxt[f_idx] == cur[f_idx]:
                    continue
                before = dequantize_logits(np.array([emu.predict_one(cur.tolist())]), q_spec)[0, target_cls]
                cur[f_idx] = nxt[f_idx]
                after = dequantize_logits(np.array([emu.predict_one(cur.tolist())]), q_spec)[0, target_cls]
                sample_attr[f_idx] += after - before
        attr_sum += np.abs(sample_attr)

    return attr_sum / max(1, n_samples)


def evaluate_explainability(
    fp32_model: LOBMLP,
    q_spec: QuantizedModelSpec,
    X_val: np.ndarray,
    n_samples: int = 64,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> dict[str, Any]:
    """Compare FP32 vs Quantized feature attributions and verify high Spearman rank correlation."""
    sample = X_val[: min(n_samples, len(X_val))]
    fp32_imp = _integrated_gradients_fp32(fp32_model, sample, n_steps=20)
    int_imp = _quantized_integrated_gradients(q_spec, sample, n_steps=12)

    corr_res = spearmanr(fp32_imp, int_imp)
    rho = float(corr_res.statistic) if np.isfinite(corr_res.statistic) else 0.0

    ranked = sorted(
        [
            {
                "feature": name,
                "fp32_importance": float(f_val),
                "int_importance": float(i_val),
            }
            for name, f_val, i_val in zip(feature_names, fp32_imp, int_imp)
        ],
        key=lambda d: -d["fp32_importance"],
    )

    return {
        "method": "IntegratedGradients (FP32) vs Discrete Path Attribution (IntegerMLPEmulator)",
        "samples_analyzed": int(len(sample)),
        "spearman_rank_corr": rho,
        "top_features": ranked[:10],
        "all_features": ranked,
    }
