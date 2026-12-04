"""Phase 7: Hardware cost estimation (ESTIMATES ONLY, not synthesis results)."""

from __future__ import annotations

import logging
import math
from typing import Any

from lob_fpga_sim.model.quant import QuantizedModelSpec

logger = logging.getLogger(__name__)

try:
    import hls4ml  # type: ignore

    HAS_HLS4ML = True
except ImportError:
    HAS_HLS4ML = False


def estimate_hardware_cost(
    q_spec: QuantizedModelSpec,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Estimate MACs, bits, cycles, DSP/BRAM/LUT, and implied latency (ESTIMATES ONLY)."""
    hw_cfg = cfg["hardware"]
    book_cfg = cfg["book"]
    parallelisms = [int(p) for p in hw_cfg["parallelism_list"]]
    freqs_mhz = [float(f) for f in hw_cfg["freq_mhz_list"]]
    budget = hw_cfg["target_device"]

    total_macs = 0
    param_bits = 0
    act_bits_sum = 0
    layer_breakdown: list[dict[str, Any]] = []

    for ls in q_spec.layers:
        macs = ls.in_features * ls.out_features
        w_bits = macs * ls.weight_bits
        b_bits = ls.out_features * ls.acc_bits
        a_bits = ls.out_features * ls.act_bits
        total_macs += macs
        param_bits += w_bits + b_bits
        act_bits_sum += a_bits
        layer_breakdown.append({
            "layer": ls.name,
            "macs": macs,
            "weight_bits": ls.weight_bits,
            "act_bits": ls.act_bits,
            "param_bits_total": w_bits + b_bits,
        })

    # Order book memory estimate:
    # Tier-1 registers: 2 sides * N * (64b px + 64b qty)
    # Tier-2 BRAM spill: 2 sides * B * (64b px + 64b qty)
    # Order table: 2*max_orders * (64b oid + 64b px + 64b qty + 8b meta)
    n_active = int(book_cfg["hw_depth_levels"])
    n_bram = int(book_cfg.get("hw_bram_levels", 4096)) if book_cfg.get("out_of_depth_policy") == "bram_spill_promote" else 0
    max_orders = int(book_cfg["hw_max_orders"])

    book_reg_bits = 2 * n_active * 128
    book_bram_bits = 2 * n_bram * 128 + (2 * max_orders) * 200
    total_bram_36k = math.ceil((param_bits + book_bram_bits) / 36864.0)

    # Rough RTL LUT estimate for book comparator/shifter + MLP control + accumulators
    book_lut_est = 2 * n_active * 320 + 2500

    design_points: list[dict[str, Any]] = []
    for p in parallelisms:
        # Pipeline stages: 1 stage input + per-layer ceil(macs / P) + 2 cycles requant/relu per layer
        mac_cycles = sum(math.ceil((ls.in_features * ls.out_features) / p) + 2 for ls in q_spec.layers)
        # Book update + feature extract overhead (~12 cycles pipelined)
        total_cycles = mac_cycles + 12
        # DSP estimate: 1 DSP48E2 can pack two 8x16 MACs or 1 16x16 MAC conservatively
        dsp_est = p + len(q_spec.layers) * 2
        lut_est = book_lut_est + p * 180 + sum(ls.out_features * 45 for ls in q_spec.layers)

        lat_by_freq: dict[str, float] = {}
        fits_by_freq: dict[str, bool] = {}
        for f_mhz in freqs_mhz:
            lat_ns = (total_cycles / f_mhz) * 1000.0
            lat_by_freq[f"{int(f_mhz)}MHz_ns"] = float(lat_ns)
            fits_by_freq[f"{int(f_mhz)}MHz"] = (
                dsp_est <= int(budget["max_dsp"])
                and total_bram_36k <= int(budget["max_bram_36k"])
                and lut_est <= int(budget["max_lut"])
                and lat_ns <= float(budget["max_latency_ns"])
            )

        design_points.append({
            "parallelism_P": p,
            "mlp_cycles_est": mac_cycles,
            "total_pipeline_cycles_est": total_cycles,
            "dsp_est": dsp_est,
            "bram_36k_est": total_bram_36k,
            "lut_est": lut_est,
            "latency_ns": lat_by_freq,
            "fits_target_budget": fits_by_freq,
        })

    hls4ml_status = "installed (ready for C-sim)" if HAS_HLS4ML else "not installed (skipped gracefully)"
    if not HAS_HLS4ML:
        logger.info("hls4ml not installed; skipping C-sim and reporting analytical RTL estimates.")

    return {
        "disclaimer": "ALL HARDWARE METRICS ARE ANALYTICAL ESTIMATES, NOT SYNTHESIS OR PLACE-AND-ROUTE RESULTS.",
        "hls4ml_status": hls4ml_status,
        "target_device": budget,
        "total_macs": total_macs,
        "model_param_bits": param_bits,
        "model_act_bits": act_bits_sum,
        "book_reg_bits_est": book_reg_bits,
        "book_bram_bits_est": book_bram_bits,
        "total_bram_36k_est": total_bram_36k,
        "layers": layer_breakdown,
        "design_points": design_points,
    }
