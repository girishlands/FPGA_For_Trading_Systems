"""Numerical fidelity verification: FP32 vs fake-quant vs bit-accurate integer emulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from lob_fpga_sim.model.int_emulator import IntegerMLPEmulator
from lob_fpga_sim.model.net import LOBMLP
from lob_fpga_sim.model.quant import QuantizedModelSpec, dequantize_logits, fake_quant_forward


def evaluate_numerical_fidelity(
    fp32_model: LOBMLP,
    q_spec: QuantizedModelSpec,
    X_int: np.ndarray,
    max_trace_samples: int = 2000,
) -> dict[str, Any]:
    """Compare FP32, fake-quant, and golden integer emulator across layers and decisions."""
    fp32_model.eval()
    X_eval = X_int[:max_trace_samples] if len(X_int) > max_trace_samples else X_int

    # 1) FP32 forward with per-layer activations
    fp32_acts: list[np.ndarray] = []
    cur_t = torch.from_numpy(X_eval.astype(np.float32))
    layers = fp32_model.linear_layers()
    with torch.no_grad():
        for idx, lin in enumerate(layers):
            cur_t = lin(cur_t)
            if idx < len(layers) - 1:
                cur_t = torch.relu(cur_t)
            fp32_acts.append(cur_t.cpu().numpy())
    fp32_logits = fp32_acts[-1]
    fp32_preds = np.argmax(fp32_logits, axis=1)

    # 2) Fake-quant exact path
    fq_logits_int, fq_acts_int, fq_ov = fake_quant_forward(X_eval, q_spec)
    fq_preds = np.argmax(fq_logits_int, axis=1)

    # 3) Bit-accurate loop-based integer emulator
    emu = IntegerMLPEmulator(q_spec)
    emu_logits_int, emu_acts_int = emu.predict_batch_with_trace(X_eval)
    emu_preds = np.argmax(emu_logits_int, axis=1)

    # Verify bit-exactness between fake-quant and integer emulator
    bit_exact = True
    per_layer_stats: list[dict[str, Any]] = []
    for l_idx, lspec in enumerate(q_spec.layers):
        fq_a = fq_acts_int[l_idx]
        emu_a = emu_acts_int[l_idx]
        max_int_diff = int(np.max(np.abs(fq_a - emu_a))) if fq_a.size else 0
        if max_int_diff != 0:
            bit_exact = False

        # Compare dequantized int activation vs FP32 activation
        deq_a = emu_a.astype(np.float64) / (2.0 ** lspec.out_frac_bits)
        abs_err = np.abs(fp32_acts[l_idx].astype(np.float64) - deq_a)

        # Compact 10-bin activation histogram
        hist_counts, hist_edges = np.histogram(emu_a.ravel(), bins=10)
        per_layer_stats.append({
            "layer": lspec.name,
            "weight_bits": lspec.weight_bits,
            "act_bits": lspec.act_bits,
            "w_frac_bits": lspec.w_frac_bits,
            "out_frac_bits": lspec.out_frac_bits,
            "shift": lspec.shift,
            "bit_exact_max_diff": max_int_diff,
            "fp32_vs_int_mean_abs_err": float(np.mean(abs_err)),
            "fp32_vs_int_max_abs_err": float(np.max(abs_err)),
            "acc_overflows": int(emu.overflow_counters.acc_overflows[l_idx]),
            "act_overflows": int(emu.overflow_counters.act_overflows[l_idx]),
            "act_hist_counts": [int(c) for c in hist_counts],
            "act_hist_edges": [float(e) for e in hist_edges],
        })

    # Also check agreement across ALL samples in X_int using vectorized fake-quant (proven bit-exact)
    with torch.no_grad():
        all_fp32_preds = np.argmax(
            fp32_model(torch.from_numpy(X_int.astype(np.float32))).cpu().numpy(),
            axis=1,
        )
    all_fq_logits, _, all_ov = fake_quant_forward(X_int, q_spec)
    all_fq_preds = np.argmax(all_fq_logits, axis=1)

    agreement_all = float(np.mean(all_fp32_preds == all_fq_preds)) if len(X_int) else 1.0
    agreement_traced = float(np.mean(fp32_preds == emu_preds)) if len(X_eval) else 1.0

    return {
        "samples_traced": int(len(X_eval)),
        "samples_total": int(len(X_int)),
        "bit_exact_vs_fakequant": bit_exact,
        "decision_agreement_traced": agreement_traced,
        "decision_agreement_total": agreement_all,
        "total_overflows": int(all_ov.total),
        "emu_overflows": int(emu.overflow_counters.total),
        "per_layer": per_layer_stats,
        "fp32_preds_sample": fp32_preds,
        "int_preds_sample": emu_preds,
        "dequantized_logits_sample": dequantize_logits(emu_logits_int, q_spec),
    }
