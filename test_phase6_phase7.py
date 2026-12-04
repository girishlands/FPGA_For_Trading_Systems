"""Phase 6 & Phase 7 tests: stress suite, adversarial search, autoencoder OOD, explainability, HW cost."""

from __future__ import annotations

from pathlib import Path

from lob_fpga_sim.data.synthetic_flow import HawkesRegimeConfig, generate_hawkes_stream
from lob_fpga_sim.features.extract import build_feature_dataset
from lob_fpga_sim.lob.hw_book import HardwareOrderBook
from lob_fpga_sim.model.qat import run_ptq_or_qat
from lob_fpga_sim.model.train import train_one_split
from lob_fpga_sim.verify.adversarial_search import run_adversarial_search
from lob_fpga_sim.verify.anomaly_detector import run_anomaly_detection
from lob_fpga_sim.verify.explainability import evaluate_explainability
from lob_fpga_sim.verify.hw_cost import estimate_hardware_cost
from lob_fpga_sim.verify.stress_tests import run_stress_suite


def _test_cfg() -> dict:
    return {
        "experiment": {"seed": 42},
        "data": {"tick_size": 0.01, "qty_step": 0.00001, "market_type": "spot"},
        "book": {"hw_depth_levels": 20, "hw_bram_levels": 512, "hw_max_orders": 1024, "out_of_depth_policy": "bram_spill_promote"},
        "l3_synth": {
            "regimes": {
                "optimistic": {"assume_cancel_fraction": 0.85},
                "base": {"assume_cancel_fraction": 0.50},
                "pessimistic": {"assume_cancel_fraction": 0.15},
            }
        },
        "model": {"arch": "mlp", "hidden_dims": [32, 16], "dropout": 0.0, "epochs": 5, "batch_size": 64, "lr": 0.002, "weight_decay": 1e-4},
        "quant": {"weight_bits": 8, "act_bits": 16, "acc_bits": 32, "rounding": "nearest", "overflow_mode": "saturate"},
        "sim": {
            "clock_mhz": 250.0, "inference_cycles": 48, "feed_in_ns": 250.0, "order_out_ns": 250.0,
            "exchange_ns": 5000.0, "jitter_sigma": 0.0, "order_qty_lots": 100, "max_position_lots": 500,
            "fat_finger_max_lots": 250, "max_drawdown_usd": 50.0, "taker_fee_bps": 5.0, "maker_fee_bps": 1.0,
            "confidence_threshold": 0.4,
        },
        "hardware": {
            "parallelism_list": [1, 4, 16, 64],
            "freq_mhz_list": [200.0, 250.0, 300.0],
            "target_device": {"name": "Alveo U200", "max_dsp": 6840, "max_bram_36k": 2160, "max_lut": 1182240, "max_latency_ns": 10000.0},
        },
    }


def test_stress_suite_all_fail_safe() -> None:
    res = run_stress_suite(_test_cfg())
    assert res["total"] == 8
    assert res["fail_safe_rate"] == 1.0, f"Failed stress scenarios: {res['scenarios']}"


def test_ai_verification_and_hw_cost(tmp_path: Path) -> None:
    cfg = _test_cfg()
    stream = generate_hawkes_stream(HawkesRegimeConfig(name="volatile", duration_sec=6.0, seed=41))
    hw = HardwareOrderBook(depth_levels=20, bram_levels=1024, max_orders=4096)
    ds = build_feature_dataset(stream, hw, horizon_ms=500, label_threshold_ticks=2)
    split = int(len(ds.ts) * 0.7)

    fp32_model, _, val_probs = train_one_split(
        ds.features[:split], ds.labels[:split], ds.features[split:], ds.labels[split:], cfg=cfg, seed=42
    )
    qat_model, q_spec = run_ptq_or_qat(
        fp32_model, ds.features[:split], ds.labels[:split], ds.features[:split], cfg=cfg, seed=42, qat_epochs=4
    )

    adv = run_adversarial_search(
        qat_model, q_spec, ds.features[split:], seed=42, n_random_trials=100, n_grad_starts=20, grad_steps=8,
        save_path=tmp_path / "adv.json"
    )
    assert (tmp_path / "adv.json").exists()
    assert adv["total_adversarial_probes"] > 0

    import numpy as np
    from lob_fpga_sim.model.quant import fake_quant_forward
    fq_logits, _, _ = fake_quant_forward(ds.features[split:], q_spec)
    int_preds = np.argmax(fq_logits, axis=1)

    ood = run_anomaly_detection(
        ds.features[:split], ds.features[split:], ds.labels[split:], val_probs, int_preds, seed=42, epochs=5
    )
    assert ood["flagged_ood"]["count"] + ood["unflagged_in_dist"]["count"] == len(ds.labels[split:])

    exp = evaluate_explainability(qat_model, q_spec, ds.features[split:], n_samples=16)
    assert -1.0 <= exp["spearman_rank_corr"] <= 1.0
    assert len(exp["top_features"]) > 0

    hwc = estimate_hardware_cost(q_spec, cfg)
    assert "ESTIMATES" in hwc["disclaimer"]
    assert len(hwc["design_points"]) == 4
    assert hwc["total_macs"] > 0
