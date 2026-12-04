"""AI-driven adversarial search maximizing FP32 vs quantized integer disagreement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lob_fpga_sim.model.int_emulator import IntegerMLPEmulator
from lob_fpga_sim.model.net import LOBMLP
from lob_fpga_sim.model.quant import QuantizedModelSpec, dequantize_logits


def run_adversarial_search(
    fp32_model: LOBMLP,
    q_spec: QuantizedModelSpec,
    X_ref: np.ndarray,
    seed: int = 42,
    n_random_trials: int = 400,
    n_grad_starts: int = 60,
    grad_steps: int = 15,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Search realistic integer feature space for FP32 vs IntegerMLPEmulator disagreement.

    Combines:
    1) Gradient-guided boundary probing: pushes reference samples toward FP32 decision boundaries
       (minimizing top-2 logit margin) where integer quantization error is most likely to flip argmax.
    2) Seeded bounded random / local perturbation search within observed [min, max] per feature.
    """
    fp32_model.eval()
    emu = IntegerMLPEmulator(q_spec)
    rng = np.random.default_rng(seed)

    f_min = np.min(X_ref, axis=0).astype(np.int64)
    f_max = np.max(X_ref, axis=0).astype(np.int64)

    worst_cases: list[dict[str, Any]] = []
    disagreements = 0
    max_logit_diff = 0.0

    def _eval_candidates(cands_int: np.ndarray, source: str) -> None:
        nonlocal disagreements, max_logit_diff
        cands_clipped = np.clip(cands_int, f_min, f_max).astype(np.int64)
        with torch.no_grad():
            fp32_logits = fp32_model(torch.from_numpy(cands_clipped.astype(np.float32))).cpu().numpy()
        int_logits, _ = emu.predict_batch_with_trace(cands_clipped)
        deq_logits = dequantize_logits(int_logits, q_spec)

        fp32_cls = np.argmax(fp32_logits, axis=1)
        int_cls = np.argmax(int_logits, axis=1)
        # Compare normalized softmax probability gap and raw logit diff
        diff_arr = np.max(np.abs(fp32_logits - deq_logits), axis=1)
        max_logit_diff = max(max_logit_diff, float(np.max(diff_arr)))

        for i in range(len(cands_clipped)):
            is_disagree = bool(fp32_cls[i] != int_cls[i])
            if is_disagree:
                disagreements += 1
            if is_disagree or len(worst_cases) < 20:
                worst_cases.append({
                    "source": source,
                    "x_int": cands_clipped[i].tolist(),
                    "fp32_class": int(fp32_cls[i]),
                    "int_class": int(int_cls[i]),
                    "max_logit_abs_err": float(diff_arr[i]),
                    "disagreement": is_disagree,
                })

    # 1) Gradient-guided boundary probing
    start_idx = rng.choice(len(X_ref), size=min(n_grad_starts, len(X_ref)), replace=False)
    x_adv = torch.tensor(X_ref[start_idx].astype(np.float32), requires_grad=True)
    for _ in range(grad_steps):
        logits = fp32_model(x_adv)
        top2_vals, _ = torch.topk(logits, k=2, dim=1)
        # Minimize margin between top-1 and top-2 classes -> move onto decision boundary
        margin_loss = torch.mean(top2_vals[:, 0] - top2_vals[:, 1])
        fp32_model.zero_grad()
        margin_loss.backward()
        with torch.no_grad():
            grad = x_adv.grad
            if grad is not None:
                step = torch.sign(grad) * 2.0
                x_adv -= step
                x_adv.clamp_(
                    torch.tensor(f_min, dtype=torch.float32),
                    torch.tensor(f_max, dtype=torch.float32),
                )
            x_adv.grad.zero_()

    boundary_int = np.rint(x_adv.detach().cpu().numpy()).astype(np.int64)
    _eval_candidates(boundary_int, "gradient_boundary")
    # Also probe +/- 1 LSB neighborhood around boundary points
    _eval_candidates(boundary_int + rng.integers(-2, 3, size=boundary_int.shape), "gradient_lsb_jitter")

    # 2) Bounded uniform random search across realistic feature envelope
    rand_cands = np.column_stack([
        rng.integers(int(f_min[j]), int(f_max[j]) + 1, size=n_random_trials)
        for j in range(X_ref.shape[1])
    ])
    _eval_candidates(rand_cands, "bounded_random")

    # Sort worst cases: disagreements first, then highest logit error
    worst_cases.sort(key=lambda d: (not d["disagreement"], -d["max_logit_abs_err"]))
    top_regression = worst_cases[:25]

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(top_regression, indent=2) + "\n", encoding="utf-8")

    total_probed = len(boundary_int) * 2 + n_random_trials
    return {
        "total_adversarial_probes": int(total_probed),
        "disagreements_found": int(disagreements),
        "adversarial_disagreement_rate": float(disagreements / max(1, total_probed)),
        "max_logit_abs_err": float(max_logit_diff),
        "regression_suite_path": str(save_path) if save_path else None,
        "top_cases": top_regression[:5],
    }
