"""Phase 8 end-to-end smoke test verifying report.md, report.html, plots, and exported model."""

from __future__ import annotations

from pathlib import Path

from lob_fpga_sim.run_all import run_pipeline


def test_e2e_run_all_smoke(tmp_path: Path) -> None:
    archive = Path("archive")
    if not (archive / "trades_20260418.parquet").exists():
        return

    # Write a fast smoke YAML config pointing outputs to tmp_path
    cfg_text = f"""
experiment:
  name: "smoke_e2e"
  seed: 42
  output_dir: "{tmp_path.as_posix()}"
data:
  symbol: "BTCUSDT"
  market_type: "spot"
  trades_path: "archive/trades_20260418.parquet"
  diffs_path: "archive/orderbook_diffs_20260418.parquet"
  snapshots_path: "archive/orderbook_snapshots_20260418.parquet"
  tick_size: 0.01
  qty_step: 0.00001
  max_events: 40000
  start_offset_minutes: 0
  source_priority:
    SNAPSHOT: 0
    BOOK_LEVEL_SET: 1
    TRADE: 2
l3_synth:
  lognormal_mu: 0.0
  lognormal_sigma: 1.1
  min_order_lots: 1
  max_splits_per_add: 8
  regimes:
    optimistic: {{cancel_mode: "front_biased", cancel_bias: 2.0, assume_cancel_fraction: 0.85}}
    base: {{cancel_mode: "uniform", cancel_bias: 0.0, assume_cancel_fraction: 0.50}}
    pessimistic: {{cancel_mode: "back_biased", cancel_bias: -2.0, assume_cancel_fraction: 0.15}}
hawkes:
  seed: 1234
  base_price_ticks: 7707200
  regimes:
    calm: {{duration_sec: 1.0, mu_add: 12.0, mu_cancel: 10.0, mu_trade: 4.0, alpha: 0.25, beta: 2.5, spread_ticks: 2, levels: 25}}
book:
  hw_depth_levels: 20
  hw_bram_levels: 4096
  hw_max_orders: 4096
  out_of_depth_policy: "bram_spill_promote"
features:
  scale_bits: 8
  trade_window_k: 20
  trade_window_ms: 1000
  horizon_ms: 1000
  label_threshold_ticks: 5
model:
  arch: "mlp"
  hidden_dims: [32, 16]
  dropout: 0.0
  epochs: 4
  batch_size: 256
  lr: 0.001
  weight_decay: 0.0001
  n_walk_forward_folds: 2
  embargo_ms: 1500
quant:
  weight_bits: 8
  act_bits: 16
  act_frac_bits: 8
  acc_bits: 32
  rounding: "nearest"
  overflow_mode: "saturate"
  lut_bits: 10
sim:
  clock_mhz: 250.0
  inference_cycles: 48
  feed_in_ns: 250.0
  order_out_ns: 250.0
  exchange_ns: 5000.0
  jitter_sigma: 0.0
  order_qty_lots: 100
  max_position_lots: 1000
  fat_finger_max_lots: 500
  max_drawdown_usd: 50.0
  taker_fee_bps: 5.0
  maker_fee_bps: 1.0
  confidence_threshold: 0.45
hardware:
  parallelism_list: [1, 4, 16, 64]
  freq_mhz_list: [200.0, 250.0, 300.0]
  target_device:
    name: "Alveo U200"
    max_dsp: 6840
    max_bram_36k: 2160
    max_lut: 1182240
    max_latency_ns: 10000.0
"""
    cfg_file = tmp_path / "smoke.yaml"
    cfg_file.write_text(cfg_text, encoding="utf-8")
    summary = run_pipeline(cfg_file, Path("lob_fpga_sim/configs/thresholds.yaml"))
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "report.html").exists()
    assert (tmp_path / "data_audit.md").exists()
    assert (tmp_path / "exported_int_model" / "int_model_spec.json").exists()
    assert (tmp_path / "latency_sweep.png").exists()
    assert (tmp_path / "confusion_matrix.png").exists()
