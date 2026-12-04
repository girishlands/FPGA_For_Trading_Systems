# FPGA Order-Book Trade-off Evaluation  Report
## Technology Stack

![HDL/Verilog](https://img.shields.io/badge/HDL-Verilog-8A2BE2)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FPGA Synthesis](https://img.shields.io/badge/FPGA-Synthesis-555555)
![C++](https://img.shields.io/badge/C%2B%2B-00599C?logo=cplusplus&logoColor=white)

**Overall Gate Status**: PASS
**Generated**: `2026-12-03 23:43:17 UTC` | **Git Hash**: `uninitialized (no .git)` | **Seed**: `42` | **Config SHA-256**: `3e7c620f721a`

> **Synthetic Order-ID Caveat**: Order IDs and queue positions are synthetic (`is_synthetic=True`); queue-dependent results are assumption-bound.
> **Hardware Cost Caveat**: All hardware resource and cycle figures are analytical **ESTIMATES**, not RTL synthesis or place-and-route results.

## Executive Summary & Pass/Fail Gates
| Check | Observed | Threshold | Status |
| --- | --- | --- | --- |
| Book Equivalence (real + all Hawkes regimes) | 100.0000% | >= 100.00% | **PASS** |
| Periodic Snapshot Reconstruction Match | 100.0000% (13 snaps) | >= 100.00% | **PASS** |
| Leakage Test (shuffled-label Macro F1) | 0.2533 | <= 0.4200 | **PASS** |
| Integer Emulator Bit-Exact vs Fake-Quant | True | True | **PASS** |
| FP32 vs Integer Decision Agreement | 100.000% | >= 99.90% | **PASS** |
| Quantization Overflows | 0 | <= 0 | **PASS** |
| Stress Suite Fail-Safe Rate | 8/8 (100.0%) | >= 100.0% | **PASS** |
| Explainability Rank Correlation (FP32 vs INT) | 0.9935 | >= 0.85 | **PASS** |
| Latency-Adjusted Net Sharpe (HW market base) | -2.740 | >= -5.00 | **PASS** |
| Backtest Fill Sanity (0 unquoted/untraded fills) | 0 | == 0 | **PASS** |

## Phase 0: Data Audit Summary
- Full audit report: [data_audit.md](file:///Users/girish/HFT_ON_FPGA/lob_fpga_sim/reports/data_audit.md)
- Dataset: `BTCUSDT` (`spot`), trades=`1,941,077`, diffs=`863,904`, snapshots=`1,434`
- Time range: `2026-04-18 00:00:00.014000+00:00` to `2026-04-18 23:59:59.914000+00:00` (event granularity `ms (1e6 ns)`)
- Integrity: duplicate trade_ids=`0`, diff strict gaps=`1`, crossed snapshots=`0`

## Phase 1 & 2: Synthetic L3 & Order Book Equivalence
| Stream / Regime | Events Checked | Match Rate | HW Degraded | Notes |
| --- | ---: | ---: | --- | --- |
| `real_l2` | 250,000 | 100.0000% | False | snaps verified=13, out_of_depth_updates=111082, bram_promotions=11863 |
| `hawkes_calm_l2` | 386 | 100.0000% | False | snaps verified=0, out_of_depth_updates=0, bram_promotions=10 |
| `hawkes_calm_l3` | 1,598 | 100.0000% | False |  |
| `hawkes_volatile_l2` | 2,908 | 100.0000% | False | snaps verified=0, out_of_depth_updates=0, bram_promotions=10 |
| `hawkes_volatile_l3` | 11,418 | 100.0000% | False |  |
| `hawkes_thin_book_l2` | 427 | 100.0000% | False | snaps verified=0, out_of_depth_updates=0, bram_promotions=0 |
| `hawkes_thin_book_l3` | 1,626 | 100.0000% | False |  |
| `hawkes_flash_crash_l2` | 2,571 | 100.0000% | False | snaps verified=0, out_of_depth_updates=0, bram_promotions=10 |
| `hawkes_flash_crash_l3` | 8,890 | 100.0000% | False |  |

### Synthetic L3 Queue Statistics (on window slice)
- `optimistic`: adds=68,398, executes=2,827, cancels=65,132, trade_vol_attributed=997,291
- `base`: adds=68,525, executes=2,831, cancels=65,150, trade_vol_attributed=997,291
- `pessimistic`: adds=68,252, executes=2,926, cancels=65,009, trade_vol_attributed=997,291

## Phase 3: Model Quality (Walk-Forward with Embargo)
- Architecture: `mlp` (`hidden_dims=[64, 32]`), Parameters=`3,587`, MACs=`3,488`
- Class balance: Down=6.7%, Flat=83.5%, Up=9.8%
- Final fold (`embargo=2000.0 ms`): Accuracy=`0.3675`, Macro F1=`0.3493`, ECE=`0.2490`
- Per-class F1: Down=`0.2426`, Flat=`0.4024`, Up=`0.4028`
- Leakage test (randomly permuted labels): Macro F1=`0.2533`

### Per-Regime Breakdown (Validation Fold)
| Regime | Samples | Macro F1 | Accuracy | ECE |
| --- | ---: | ---: | ---: | ---: |
| `calm_low_activity` | 926 | 0.3104 | 0.3672 | 0.2207 |
| `active_high_flow` | 693 | 0.3730 | 0.3680 | 0.2888 |
| `tight_spread` | 1618 | 0.3495 | 0.3677 | 0.2486 |

## Phase 4: Quantization, Bit-Accurate Emulator & Bit-Width Search
- Bit-exact (`IntegerMLPEmulator` vs `fake_quant_forward`): **True**
- Decision agreement (FP32 vs INT): **100.000%** (traced=100.000%)
- Total overflows: **0**
- Mixed-precision greedy search result: `weight_bits=[8, 6, 8]`, `act_bits=[16, 16, 16]`, agreement=`100.000%`, param_bits=`23,808`

| Layer | W/A Bits | Q-Shift | Bit-Exact Max Diff | FP32 vs INT MAE | FP32 vs INT Max Err | Overflows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `linear_0` | W8A16 | 8 | 0 | 0.00313 | 0.47146 | 0 |
| `linear_1` | W8A16 | 9 | 0 | 0.00350 | 0.52308 | 0 |
| `linear_2` | W8A16 | 8 | 0 | 0.00478 | 0.21887 | 0 |

## Phase 5: Latency-Aware & Queue-Aware Backtest
- Data resolution note: Book diff timestamps have min spacing 94.00 ms (1 ms resolution). Sub-millisecond sweep points (50ns..50us) are coarser than data granularity and truncated; sweeping [0ms, 1ms, 10ms, 100ms, 500ms, 1000ms].
- Configured HW Market Run (`delay=5692 ns`, taker=5.0 bps): Gross PnL=`$1.2501`, Net PnL=`$-4.8422`, Fees=`$6.0923`, Net Sharpe=`-2.740`, Max DD=`$4.8748`, Hit Rate=`6.76%`, Turnover=`$12184.52`, Avg Slippage=`0.001 bps`, Fills=`158`, Invalid Fills=`0`
- Break-even latency: `None (net PnL <= 0 or flat across sweep due to taker fee drag)`

### Synthetic-Queue Sensitivity (Limit Order Mode, Maker Fee)
- Net PnL spread across optimistic/base/pessimistic: `$0.0210` | Robust (no sign flip): **True**
| Queue Regime | Fills | Gross PnL (USD) | Net PnL (USD) | Net Sharpe | Hit Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `optimistic` | 10 | -0.1135 | -0.1906 | -2.507 | 0.00% |
| `base` | 9 | -0.1002 | -0.1696 | -2.009 | 0.00% |
| `pessimistic` | 9 | -0.1002 | -0.1696 | -1.864 | 0.00% |

## Phase 6: Stress Tests & AI-Driven Verification
- Stress suite: **8/8** fail-safe
| Scenario | Fail-Safe | Detail |
| --- | --- | --- |
| `flash_crash` | True | fills=10, invalid_fills=0, net_pnl=-0.3851 |
| `empty_bid_ask_side` | True | features_extracted=False, orders_submitted=0 |
| `message_burst_10x` | True | events=1118, match_rate=1.0000 |
| `nan_garbage_fields` | True | kill_switch=True, reason='NaN market/feature field detected' |
| `crossed_book` | True | crossed=True, orders_submitted=0 |
| `feed_gap` | True | state=INVALID, halt_signals=True, gaps=1 |
| `duplicate_packets` | True | best_bid=(100, 60), stale_dropped=2 |
| `order_table_overflow` | True | degraded=True, drops=6, risk_blocked=True |

- **Adversarial Search**: probed `520` bounded/gradient-boundary inputs; disagreements found=`7` (`1.35%`), max logit abs err=`0.24327`. Regression suite saved to `lob_fpga_sim/reports/adversarial_regression.json`.
- **Autoencoder OOD Anomaly Detector** (`95th pct MSE=1.0151`): Flagged OOD (`n=44`, F1=`0.4363`, FP32-INT agree=`100.00%`) vs Unflagged In-Dist (`n=1575`, F1=`0.3825`, FP32-INT agree=`100.00%`).
- **Explainability** (IntegratedGradients (FP32) vs Discrete Path Attribution (IntegerMLPEmulator)): Spearman rank correlation = **0.9935**

## Phase 7: Estimated Hardware Cost (ESTIMATES ONLY)
- ALL HARDWARE METRICS ARE ANALYTICAL ESTIMATES, NOT SYNTHESIS OR PLACE-AND-ROUTE RESULTS.
- `hls4ml` status: installed (ready for C-sim)
- Model MACs=`3,488`, Model Param Bits=`31,072`, Model Act Bits=`1,584`, Book Reg Bits=`5,120`, Book BRAM Bits=`2,686,976`, Total BRAM_36K Est=`74`

| Parallelism P | Pipeline Cycles Est | DSP Est | BRAM_36K Est | LUT Est | Latency @ 200MHz | Latency @ 250MHz | Latency @ 300MHz | Fits 250MHz Budget |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 3506 | 7 | 74 | 19,935 | 17530.0 ns | 14024.0 ns | 11686.7 ns | False |
| 4 | 890 | 10 | 74 | 20,475 | 4450.0 ns | 3560.0 ns | 2966.7 ns | True |
| 16 | 236 | 22 | 74 | 22,635 | 1180.0 ns | 944.0 ns | 786.7 ns | True |
| 64 | 73 | 70 | 74 | 31,275 | 365.0 ns | 292.0 ns | 243.3 ns | True |

## Plots
![confusion_matrix.png](confusion_matrix.png)
![activation_histograms.png](activation_histograms.png)
![latency_sweep.png](latency_sweep.png)
![queue_sensitivity.png](queue_sensitivity.png)
![explainability_importance.png](explainability_importance.png)

## Assumptions & Limitations
- **Synthetic Order IDs**: Order IDs and queue positions are synthetic (`is_synthetic=True`); queue-dependent results are assumption-bound.
- **Single-Asset, Single-Day Scope**: Real dataset covers 1 UTC day (`2026-04-18`) of `BTCUSDT` Spot; walk-forward splits use intra-day chronological blocks with strict embargo >= H.
- **Timestamp Granularity**: Binance Spot diff timestamps are quantized to 1 ms (`1e6 ns`) on ~100 ms cadence, limiting sub-millisecond latency differentiation on historical replay.
- **Two-Tier FPGA Book**: `HardwareOrderBook` keeps `N=20` active top-of-book registers backed by a fixed `B=4096` BRAM spill array (`bram_spill_promote`) so cancellations in top-20 promote level #21 without losing 100% equivalence.
- **Hardware Estimates**: Cycle, DSP, BRAM, and LUT counts are analytical estimates, not synthesis/place-and-route numbers.

## Experiment Configuration
```yaml
# Default configuration for lob_fpga_sim
experiment:
  name: "btcusdt_20260418_fpga_verify"
  seed: 42
  output_dir: "lob_fpga_sim/reports"

data:
  symbol: "BTCUSDT"
  market_type: "spot" # spot (U/u continuity) vs futures (pu continuity)
  trades_path: "archive/trades_20260418.parquet"
  diffs_path: "archive/orderbook_diffs_20260418.parquet"
  snapshots_path: "archive/orderbook_snapshots_20260418.parquet"
  tick_size: 0.01
  qty_step: 0.00001
  timestamp_unit: "ns" # internal integer representation: nanoseconds since epoch
  # Windowing for fast/full pipeline runs; null means full day
  max_events: 250000
  start_offset_minutes: 0
  # Priority for events sharing exact same timestamp: smaller runs first
  # SNAPSHOT (0) -> BOOK_LEVEL_SET (1) -> TRADE (2) -> synthetic L3 (derived inline)
  source_priority:
    SNAPSHOT: 0
    BOOK_LEVEL_SET: 1
    TRADE: 2

l3_synth:
  # Heavy-tailed lognormal distribution for synthetic ADD sizes (in lots, scaled around remainder)
  lognormal_mu: 0.0
  lognormal_sigma: 1.1
  min_order_lots: 1
  max_splits_per_add: 8
  # Queue-position / cancel-bias regimes: optimistic, base, pessimistic
  # cancel_fifo_bias: probability weight toward front (0.0=uniform, 1.0=front-heavy, -1.0=back-heavy)
  regimes:
    optimistic:
      cancel_mode: "front_biased"
      cancel_bias: 2.0
      assume_cancel_fraction: 0.85
    base:
      cancel_mode: "uniform"
      cancel_bias: 0.0
      assume_cancel_fraction: 0.50
    pessimistic:
      cancel_mode: "back_biased"
      cancel_bias: -2.0
      assume_cancel_fraction: 0.15

hawkes:
  seed: 1234
  base_price_ticks: 7707200 # 77072.00
  regimes:
    calm:
      duration_sec: 10.0
      mu_add: 12.0
      mu_cancel: 10.0
      mu_trade: 4.0
      alpha: 0.25
      beta: 2.5
      spread_ticks: 2
      levels: 25
    volatile:
      duration_sec: 10.0
      mu_add: 45.0
      mu_cancel: 40.0
      mu_trade: 25.0
      alpha: 0.55
      beta: 2.0
      spread_ticks: 6
      levels: 25
    thin_book:
      duration_sec: 10.0
      mu_add: 8.0
      mu_cancel: 9.0
      mu_trade: 6.0
      alpha: 0.35
      beta: 2.0
      spread_ticks: 15
      levels: 12
    flash_crash:
      duration_sec: 8.0
      mu_add: 30.0
      mu_cancel: 60.0
      mu_trade: 50.0
      alpha: 0.72
      beta: 1.8
      spread_ticks: 25
      levels: 25

book:
  hw_depth_levels: 20
  hw_bram_levels: 4096 # Tier-2 fixed BRAM spill bank; set 0 for pure-register N=20 drop mode
  hw_max_orders: 4096
  out_of_depth_policy: "bram_spill_promote" # bram_spill_promote | drop_and_count

features:
  # Integer / fixed-point output scale
  scale_bits: 8 # Q24.8 fixed-point for ratios/imbalances
  trade_window_k: 20
  trade_window_ms: 1000
  horizon_ms: 1000
  label_threshold_ticks: 5 # +/- 0.05 USD around mid

model:
  arch: "mlp"
  hidden_dims: [64, 32]
  dropout: 0.1
  epochs: 12
  batch_size: 512
  lr: 0.001
  weight_decay: 0.0001
  n_walk_forward_folds: 4
  embargo_ms: 2000

quant:
  weight_bits: 8
  act_bits: 16
  act_frac_bits: 8
  acc_bits: 32
  rounding: "nearest" # nearest | truncate
  overflow_mode: "saturate" # saturate | wrap
  lut_bits: 10

sim:
  clock_mhz: 250.0
  inference_cycles: 48
  feed_in_ns: 250.0
  order_out_ns: 250.0
  exchange_ns: 5000.0
  jitter_sigma: 0.0 # deterministic default; >0 adds lognormal jitter
  order_qty_lots: 100 # 0.001 BTC
  max_position_lots: 1000 # 0.01 BTC
  fat_finger_max_lots: 500
  max_drawdown_usd: 50.0
  taker_fee_bps: 5.0
  maker_fee_bps: 1.0
  confidence_threshold: 0.45

hardware:
  parallelism_list: [1, 4, 16, 64]
  freq_mhz_list: [200.0, 250.0, 300.0]
  target_device:
    name: "Xilinx Alveo U200"
    max_dsp: 6840
    max_bram_36k: 2160
    max_lut: 1182240
    max_latency_ns: 10000.0
