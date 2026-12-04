"""Phase 4 tests: quantization, QAT, bit-exact integer emulator, export/reload, bitwidth search."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lob_fpga_sim.data.synthetic_flow import HawkesRegimeConfig, generate_hawkes_stream
from lob_fpga_sim.features.extract import build_feature_dataset
from lob_fpga_sim.lob.hw_book import HardwareOrderBook
from lob_fpga_sim.model.int_emulator import IntegerMLPEmulator
from lob_fpga_sim.model.qat import run_ptq_or_qat
from lob_fpga_sim.model.quant import calibrate_quant_spec, fake_quant_forward
from lob_fpga_sim.model.train import train_one_split
from lob_fpga_sim.verify.bitwidth_search import greedy_bitwidth_search
from lob_fpga_sim.verify.numerical_fidelity import evaluate_numerical_fidelity


def test_int_emulator_bit_exact_and_export_reload(tmp_path: Path) -> None:
    stream = generate_hawkes_stream(HawkesRegimeConfig(name="volatile", duration_sec=8.0, seed=31))
    hw = HardwareOrderBook(depth_levels=20, bram_levels=1024, max_orders=4096)
    ds = build_feature_dataset(stream, hw, horizon_ms=500, label_threshold_ticks=2)
    split = int(len(ds.ts) * 0.7)

    cfg = {
        "model": {
            "arch": "mlp",
            "hidden_dims": [32, 16],
            "dropout": 0.0,
            "epochs": 6,
            "batch_size": 64,
            "lr": 0.002,
            "weight_decay": 1e-4,
        },
        "quant": {
            "weight_bits": 8,
            "act_bits": 16,
            "acc_bits": 32,
            "rounding": "nearest",
            "overflow_mode": "saturate",
        },
    }

    fp32_model, _, _ = train_one_split(
        ds.features[:split], ds.labels[:split], ds.features[split:], ds.labels[split:], cfg=cfg, seed=42
    )
    qat_model, q_spec = run_ptq_or_qat(
        fp32_model, ds.features[:split], ds.labels[:split], ds.features[:split], cfg=cfg, seed=42, qat_epochs=6
    )

    fidelity = evaluate_numerical_fidelity(qat_model, q_spec, ds.features[split:], max_trace_samples=200)
    assert fidelity["bit_exact_vs_fakequant"] is True
    assert fidelity["total_overflows"] == 0
    assert fidelity["decision_agreement_total"] >= 0.99

    # Export to .npy and .json and verify reloaded emulator matches bit-for-bit
    emu = IntegerMLPEmulator(q_spec)
    emu.export_artifacts(tmp_path)
    assert (tmp_path / "int_model_spec.json").exists()
    assert (tmp_path / "layer_0_weight.npy").exists()

    reloaded = IntegerMLPEmulator.from_exported(tmp_path)
    x_sample = ds.features[split : split + 50]
    out1, _ = emu.predict_batch_with_trace(x_sample)
    out2, _ = reloaded.predict_batch_with_trace(x_sample)
    assert np.array_equal(out1, out2)

    # Also test wrap overflow mode triggers and counts cleanly when forced to 4-bit act
    wrap_spec = calibrate_quant_spec(qat_model, ds.features[:split], weight_bits=8, act_bits=4, overflow_mode="wrap")
    fq_out, _, ov = fake_quant_forward(x_sample, wrap_spec)
    emu_wrap = IntegerMLPEmulator(wrap_spec)
    emu_out, _ = emu_wrap.predict_batch_with_trace(x_sample)
    assert np.array_equal(fq_out, emu_out)

    # Greedy mixed-precision bitwidth search
    bw = greedy_bitwidth_search(qat_model, ds.features[:split], ds.features[split:], agreement_threshold=0.99)
    assert bw["final_agreement"] >= 0.99
    assert bw["final_overflows"] == 0
