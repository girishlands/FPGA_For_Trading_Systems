"""Greedy mixed-precision bit-width search under decision-agreement and zero-overflow constraints."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from lob_fpga_sim.model.net import LOBMLP
from lob_fpga_sim.model.quant import calibrate_quant_spec, fake_quant_forward


def greedy_bitwidth_search(
    fp32_model: LOBMLP,
    X_calib: np.ndarray,
    X_eval: np.ndarray,
    agreement_threshold: float = 0.999,
    candidate_w_bits: tuple[int, ...] = (16, 12, 10, 8, 6, 4),
    candidate_a_bits: tuple[int, ...] = (16, 12, 10, 8, 6),
) -> dict[str, Any]:
    """Find minimum per-layer (weight_bits, act_bits) satisfying agreement >= thr & overflows == 0."""
    n_layers = len(fp32_model.linear_layers())
    fp32_model.eval()
    with torch.no_grad():
        fp32_preds = np.argmax(
            fp32_model(torch.from_numpy(X_eval.astype(np.float32))).cpu().numpy(),
            axis=1,
        )

    w_bits = [candidate_w_bits[0]] * n_layers
    a_bits = [candidate_a_bits[0]] * n_layers
    history: list[dict[str, Any]] = []

    def _eval_cfg(wb_list: list[int], ab_list: list[int]) -> tuple[float, int]:
        spec = calibrate_quant_spec(
            fp32_model, X_calib, weight_bits=wb_list, act_bits=ab_list
        )
        logits_int, _, ov = fake_quant_forward(X_eval, spec)
        preds = np.argmax(logits_int, axis=1)
        agree = float(np.mean(preds == fp32_preds)) if len(X_eval) else 1.0
        return agree, int(ov.total)

    base_agree, base_ov = _eval_cfg(w_bits, a_bits)

    # Greedily reduce each layer's weight bits, then activation bits
    for l_idx in range(n_layers):
        for cand in candidate_w_bits[1:]:
            trial_w = list(w_bits)
            trial_w[l_idx] = cand
            agree, ov = _eval_cfg(trial_w, a_bits)
            history.append({
                "layer": l_idx,
                "param": "weight_bits",
                "candidate": cand,
                "agreement": agree,
                "overflows": ov,
                "accepted": agree >= agreement_threshold and ov == 0,
            })
            if agree >= agreement_threshold and ov == 0:
                w_bits = trial_w
            else:
                break

    for l_idx in range(n_layers):
        for cand in candidate_a_bits[1:]:
            trial_a = list(a_bits)
            trial_a[l_idx] = cand
            agree, ov = _eval_cfg(w_bits, trial_a)
            history.append({
                "layer": l_idx,
                "param": "act_bits",
                "candidate": cand,
                "agreement": agree,
                "overflows": ov,
                "accepted": agree >= agreement_threshold and ov == 0,
            })
            if agree >= agreement_threshold and ov == 0:
                a_bits = trial_a
            else:
                break

    final_agree, final_ov = _eval_cfg(w_bits, a_bits)
    layers = fp32_model.linear_layers()
    param_bits = sum((lin.in_features * lin.out_features) * wb for lin, wb in zip(layers, w_bits))
    act_bits_total = sum(lin.out_features * ab for lin, ab in zip(layers, a_bits))

    return {
        "agreement_threshold": agreement_threshold,
        "initial_agreement": base_agree,
        "final_weight_bits": w_bits,
        "final_act_bits": a_bits,
        "final_agreement": final_agree,
        "final_overflows": final_ov,
        "total_param_bits": int(param_bits),
        "total_act_bits": int(act_bits_total),
        "search_steps": history,
    }
