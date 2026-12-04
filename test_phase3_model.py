"""Phase 3 tests: causal feature extraction, leakage tests, walk-forward embargo, and model stats."""

from __future__ import annotations

import numpy as np

from lob_fpga_sim.data.synthetic_flow import HawkesRegimeConfig, generate_hawkes_stream
from lob_fpga_sim.features.extract import (
    FEATURE_NAMES,
    FEATURE_SPECS,
    CausalFeatureExtractor,
    build_feature_dataset,
)
from lob_fpga_sim.lob.events import Event, EventType, Side
from lob_fpga_sim.lob.hw_book import HardwareOrderBook
from lob_fpga_sim.model.net import LOBMLP, count_macs, count_parameters
from lob_fpga_sim.model.train import run_walk_forward_training, walk_forward_splits


def test_feature_causality_no_future_peeking() -> None:
    """Perturbing all events strictly after decision_ts must leave extracted features identical."""
    stream = generate_hawkes_stream(HawkesRegimeConfig(name="calm", duration_sec=3.0, seed=5))
    mid_idx = len(stream) // 2
    decision_ts = stream[mid_idx].ts

    # Stream A: original
    hw_a = HardwareOrderBook(depth_levels=20, bram_levels=512, max_orders=1024)
    ext_a = CausalFeatureExtractor()
    for ev in stream[: mid_idx + 1]:
        if ev.event_type == EventType.TRADE:
            ext_a.on_trade(ev)
        else:
            hw_a.apply(ev)
            if ev.event_type == EventType.BOOK_LEVEL_SET:
                ext_a.on_book_update(hw_a)
    vec_a = ext_a.extract(hw_a, decision_ts)

    # Stream B: future events after decision_ts massively corrupted
    corrupted_future = [
        Event(
            ts=ev.ts,
            event_type=ev.event_type,
            side=ev.side,
            px_ticks=ev.px_ticks + 5000,
            qty_lots=999_999,
            is_buyer_maker=ev.is_buyer_maker,
            first_update_id=ev.first_update_id,
            final_update_id=ev.final_update_id,
            seq_id=ev.seq_id,
        )
        for ev in stream[mid_idx + 1 :]
    ]
    stream_b = stream[: mid_idx + 1] + corrupted_future

    hw_b = HardwareOrderBook(depth_levels=20, bram_levels=512, max_orders=1024)
    ext_b = CausalFeatureExtractor()
    for ev in stream_b:
        if ev.ts > decision_ts:
            break
        if ev.event_type == EventType.TRADE:
            ext_b.on_trade(ev)
        else:
            hw_b.apply(ev)
            if ev.event_type == EventType.BOOK_LEVEL_SET:
                ext_b.on_book_update(hw_b)
    vec_b = ext_b.extract(hw_b, decision_ts)

    assert vec_a is not None
    assert vec_a == vec_b
    assert len(vec_a) == len(FEATURE_NAMES) == len(FEATURE_SPECS)
    assert all(isinstance(v, int) for v in vec_a)

    # Deliberately peeked future check: verifying a leaky extractor WOULD fail equality
    ext_leaky = CausalFeatureExtractor()
    hw_leaky = HardwareOrderBook(depth_levels=20, bram_levels=512, max_orders=1024)
    for ev in stream_b:
        if ev.event_type == EventType.TRADE:
            ext_leaky.on_trade(ev)
        else:
            hw_leaky.apply(ev)
            if ev.event_type == EventType.BOOK_LEVEL_SET:
                ext_leaky.on_book_update(hw_leaky)
    vec_leaky = ext_leaky.extract(hw_leaky, stream_b[-1].ts)
    assert vec_leaky != vec_a


def test_walk_forward_embargo_and_shuffled_label_leakage() -> None:
    stream = generate_hawkes_stream(HawkesRegimeConfig(name="volatile", duration_sec=8.0, seed=21))
    hw = HardwareOrderBook(depth_levels=20, bram_levels=1024, max_orders=4096)
    ds = build_feature_dataset(
        stream, hw, trade_window_k=10, trade_window_ms=500, horizon_ms=500, label_threshold_ticks=2
    )
    assert len(ds.ts) > 200

    embargo_ns = 1_000_000_000
    splits = walk_forward_splits(ds.ts, n_folds=3, embargo_ns=embargo_ns)
    assert len(splits) >= 2
    for tr, va in splits:
        assert tr[-1] < va[0]
        assert int(ds.ts[va[0]]) - int(ds.ts[tr[-1]]) >= embargo_ns

    cfg = {
        "features": {"horizon_ms": 500},
        "model": {
            "arch": "mlp",
            "hidden_dims": [32, 16],
            "dropout": 0.0,
            "epochs": 6,
            "batch_size": 64,
            "lr": 0.002,
            "weight_decay": 1e-4,
            "n_walk_forward_folds": 3,
            "embargo_ms": 1000,
        },
    }
    res = run_walk_forward_training(ds.ts, ds.features, ds.labels, cfg=cfg, seed=42)
    assert res["param_count"] == count_parameters(res["model"])
    assert res["mac_count"] == count_macs(res["model"])
    assert res["leakage_shuffled_macro_f1"] <= 0.45
    assert 0.0 <= res["final_fold_metrics"]["ece"] <= 1.0
