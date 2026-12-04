"""Fixed-point quantization specs, calibration, overflow tracking, and exact fake-quant mirror."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import torch

from lob_fpga_sim.model.net import LOBMLP


@dataclass(frozen=True)
class LayerQuantSpec:
    """Fixed-point specification for one Linear (+ optional ReLU) layer."""

    name: str
    in_features: int
    out_features: int
    weight_bits: int
    act_bits: int
    acc_bits: int
    w_frac_bits: int
    in_frac_bits: int
    out_frac_bits: int
    shift: int  # (w_frac_bits + in_frac_bits) - out_frac_bits
    rounding: str = "nearest"  # nearest | truncate
    overflow_mode: str = "saturate"  # saturate | wrap
    has_relu: bool = True


@dataclass
class QuantizedModelSpec:
    """Complete exported integer specification matching RTL arithmetic."""

    layers: list[LayerQuantSpec]
    weights_int: list[np.ndarray]  # int64 (out, in)
    biases_int: list[np.ndarray]  # int64 (out,)


@dataclass
class OverflowCounters:
    """Per-layer accumulator and activation overflow counts."""

    acc_overflows: list[int] = field(default_factory=list)
    act_overflows: list[int] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(self.acc_overflows) + sum(self.act_overflows)


def _signed_bounds(bits: int) -> tuple[int, int]:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return lo, hi


def _wrap_signed_np(val: np.ndarray, bits: int) -> np.ndarray:
    mod = 1 << bits
    half = 1 << (bits - 1)
    return ((val + half) % mod) - half


def _choose_frac_bits(max_abs: float, total_bits: int, headroom_bits: int = 1) -> int:
    """Choose fractional bit count so `max_abs` fits in `total_bits` signed with headroom."""
    avail_int_bits = max(0, total_bits - 1 - headroom_bits)
    if max_abs <= 1e-12:
        return max(0, total_bits - 2)
    # Allow negative needed_int when max_abs < 0.5 so small weights/activations use full bit-width
    needed_int = math.ceil(math.log2(max_abs + 1e-12))
    frac = avail_int_bits - needed_int
    return max(-16, min(28, int(frac)))


def calibrate_quant_spec(
    model: LOBMLP,
    X_calib: np.ndarray,
    weight_bits: int | list[int] = 8,
    act_bits: int | list[int] = 16,
    acc_bits: int = 32,
    rounding: str = "nearest",
    overflow_mode: str = "saturate",
    headroom_bits: int = 1,
) -> QuantizedModelSpec:
    """Calibrate per-layer dyadic Q-formats from weights and calibration activations."""
    layers = model.linear_layers()
    n_layers = len(layers)
    w_bits_list = [weight_bits] * n_layers if isinstance(weight_bits, int) else list(weight_bits)
    a_bits_list = [act_bits] * n_layers if isinstance(act_bits, int) else list(act_bits)
    assert len(w_bits_list) == n_layers and len(a_bits_list) == n_layers

    model.eval()
    cur_x = torch.from_numpy(X_calib.astype(np.float32))
    layer_max_acts: list[float] = []
    with torch.no_grad():
        for idx, lin in enumerate(layers):
            cur_x = lin(cur_x)
            if idx < n_layers - 1:
                cur_x = torch.relu(cur_x)
            layer_max_acts.append(float(torch.max(torch.abs(cur_x)).item()))

    specs: list[LayerQuantSpec] = []
    weights_q: list[np.ndarray] = []
    biases_q: list[np.ndarray] = []

    in_frac = 0  # Layer 0 input is raw integer feature vector (int16)
    for idx, lin in enumerate(layers):
        wb = w_bits_list[idx]
        ab = a_bits_list[idx]
        has_relu = idx < n_layers - 1

        w_np = lin.weight.detach().cpu().numpy().astype(np.float64)
        b_np = lin.bias.detach().cpu().numpy().astype(np.float64)

        max_w = float(np.max(np.abs(w_np)))
        w_frac = _choose_frac_bits(max_w, wb, headroom_bits=0)
        out_frac = _choose_frac_bits(layer_max_acts[idx], ab, headroom_bits=headroom_bits)

        # Ensure shift >= 0 by clamping out_frac <= w_frac + in_frac
        if out_frac > w_frac + in_frac:
            out_frac = w_frac + in_frac
        shift = (w_frac + in_frac) - out_frac

        w_lo, w_hi = _signed_bounds(wb)
        wq = np.clip(np.rint(w_np * (2.0 ** w_frac)), w_lo, w_hi).astype(np.int64)

        acc_lo, acc_hi = _signed_bounds(acc_bits)
        bq = np.clip(np.rint(b_np * (2.0 ** (w_frac + in_frac))), acc_lo, acc_hi).astype(np.int64)

        specs.append(
            LayerQuantSpec(
                name=f"linear_{idx}",
                in_features=int(lin.in_features),
                out_features=int(lin.out_features),
                weight_bits=int(wb),
                act_bits=int(ab),
                acc_bits=int(acc_bits),
                w_frac_bits=int(w_frac),
                in_frac_bits=int(in_frac),
                out_frac_bits=int(out_frac),
                shift=int(shift),
                rounding=rounding,
                overflow_mode=overflow_mode,
                has_relu=has_relu,
            )
        )
        weights_q.append(wq)
        biases_q.append(bq)
        in_frac = out_frac

    return QuantizedModelSpec(layers=specs, weights_int=weights_q, biases_int=biases_q)


def fake_quant_forward(
    X_int: np.ndarray,
    q_spec: QuantizedModelSpec,
) -> tuple[np.ndarray, list[np.ndarray], OverflowCounters]:
    """Vectorized integer-mirror fake-quant forward pass (bit-exact with int_emulator.py)."""
    cur = X_int.astype(np.int64)
    counters = OverflowCounters(
        acc_overflows=[0] * len(q_spec.layers),
        act_overflows=[0] * len(q_spec.layers),
    )
    activations: list[np.ndarray] = []

    for idx, (lspec, wq, bq) in enumerate(zip(q_spec.layers, q_spec.weights_int, q_spec.biases_int)):
        acc = cur @ wq.T + bq[None, :]

        acc_lo, acc_hi = _signed_bounds(lspec.acc_bits)
        acc_ov = int(np.sum((acc < acc_lo) | (acc > acc_hi)))
        counters.acc_overflows[idx] = acc_ov
        if acc_ov > 0:
            if lspec.overflow_mode == "wrap":
                acc = _wrap_signed_np(acc, lspec.acc_bits)
            else:
                acc = np.clip(acc, acc_lo, acc_hi)

        if lspec.shift > 0:
            if lspec.rounding == "nearest":
                half = 1 << (lspec.shift - 1)
                scaled = (acc + half) >> lspec.shift
            else:
                scaled = acc >> lspec.shift
        elif lspec.shift < 0:
            scaled = acc << (-lspec.shift)
        else:
            scaled = acc

        if lspec.has_relu:
            scaled = np.maximum(scaled, 0)

        act_lo, act_hi = _signed_bounds(lspec.act_bits)
        act_ov = int(np.sum((scaled < act_lo) | (scaled > act_hi)))
        counters.act_overflows[idx] = act_ov
        if act_ov > 0:
            if lspec.overflow_mode == "wrap":
                scaled = _wrap_signed_np(scaled, lspec.act_bits)
            else:
                scaled = np.clip(scaled, act_lo, act_hi)

        activations.append(scaled.copy())
        cur = scaled

    return cur, activations, counters


def dequantize_logits(logits_int: np.ndarray, q_spec: QuantizedModelSpec) -> np.ndarray:
    """Convert final integer logits back to float32 using output fractional scale."""
    out_frac = q_spec.layers[-1].out_frac_bits
    return logits_int.astype(np.float64) / (2.0 ** out_frac)
