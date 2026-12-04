"""Phase 5 tests: latency model, risk limits, event-driven causality, queue regimes, fill sanity."""

from __future__ import annotations

from lob_fpga_sim.data.synthetic_flow import HawkesRegimeConfig, generate_hawkes_stream
from lob_fpga_sim.lob.events import Event, EventType, Side
from lob_fpga_sim.sim.backtest import run_event_backtest
from lob_fpga_sim.sim.latency_model import LatencyConfig, LatencyModel
from lob_fpga_sim.sim.risk import RiskConfig, RiskManager


def _base_sim_cfg() -> dict:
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
        "sim": {
            "clock_mhz": 250.0,
            "inference_cycles": 50,
            "feed_in_ns": 250.0,
            "order_out_ns": 250.0,
            "exchange_ns": 5000.0,
            "jitter_sigma": 0.0,
            "order_qty_lots": 100,
            "max_position_lots": 300,
            "fat_finger_max_lots": 200,
            "max_drawdown_usd": 50.0,
            "taker_fee_bps": 5.0,
            "maker_fee_bps": 1.0,
            "confidence_threshold": 0.4,
        },
    }


def test_latency_model_calculation() -> None:
    lm = LatencyModel(LatencyConfig(clock_mhz=250.0, inference_cycles=50, feed_in_ns=250.0, order_out_ns=250.0, exchange_ns=5000.0))
    # 50 / 250 MHz = 0.2 us = 200 ns -> total = 200 + 250 + 250 + 5000 = 5700 ns
    assert lm.deterministic_total_ns == 5700
    assert lm.sample_delay_ns() == 5700


def test_backtest_fills_at_arrival_not_signal_time() -> None:
    """Signal emitted at ts=1000 with delay=1000ns MUST fill against ts=2000 book, NOT ts=1000 book."""
    events = [
        Event(ts=1000, event_type=EventType.SNAPSHOT, final_update_id=10, bids=((1000, 500),), asks=((1002, 500),)),
        Event(ts=1000, event_type=EventType.BOOK_LEVEL_SET, side=Side.ASK, px_ticks=1002, qty_lots=500, first_update_id=11, final_update_id=11),
        # At ts=2000, ask jumps to 1010!
        Event(ts=2000, event_type=EventType.BOOK_LEVEL_SET, side=Side.ASK, px_ticks=1002, qty_lots=0, first_update_id=12, final_update_id=12),
        Event(ts=2000, event_type=EventType.BOOK_LEVEL_SET, side=Side.ASK, px_ticks=1010, qty_lots=500, first_update_id=13, final_update_id=13),
        Event(ts=3000, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=1000, qty_lots=500, first_update_id=14, final_update_id=14),
    ]
    signals = {1000: (2, 0.9)}  # BUY signal at ts=1000
    cfg = _base_sim_cfg()

    res_0 = run_event_backtest(events, signals, cfg, order_mode="market", override_delay_ns=0)
    res_delayed = run_event_backtest(events, signals, cfg, order_mode="market", override_delay_ns=1500)
    assert res_0.n_fills == 1
    assert res_delayed.n_fills == 1
    assert res_0.sanity_invalid_fills == 0
    assert res_delayed.sanity_invalid_fills == 0
    # Delayed order pays 1010 instead of 1002, so net PnL is strictly lower
    assert res_delayed.gross_pnl_usd < res_0.gross_pnl_usd


def test_risk_limits_and_kill_switch() -> None:
    rm = RiskManager(RiskConfig(max_position_lots=200, fat_finger_max_lots=150, max_drawdown_usd=10.0))
    assert rm.approve_order(0, 1, 100, book_valid=True, book_degraded=False) is True
    # Fat finger
    assert rm.approve_order(0, 1, 180, book_valid=True, book_degraded=False) is False
    # Position cap
    assert rm.approve_order(150, 1, 100, book_valid=True, book_degraded=False) is False
    # Invalid / degraded book
    assert rm.approve_order(0, 1, 50, book_valid=False, book_degraded=False) is False
    assert rm.approve_order(0, 1, 50, book_valid=True, book_degraded=True) is False
    # Kill switch on drawdown
    rm.update_equity(20.0)
    rm.update_equity(9.0)
    assert rm.counters.kill_switch_triggered is True
    assert rm.approve_order(0, 1, 50, book_valid=True, book_degraded=False) is False


def test_backtest_queue_regimes_on_hawkes() -> None:
    stream = generate_hawkes_stream(HawkesRegimeConfig(name="volatile", duration_sec=4.0, seed=19))
    cfg = _base_sim_cfg()
    signals = {
        e.ts: (2 if (i % 3 == 0) else 0, 0.8)
        for i, e in enumerate(stream)
        if e.event_type == EventType.BOOK_LEVEL_SET and i % 10 == 0
    }
    for reg in ("optimistic", "base", "pessimistic"):
        res = run_event_backtest(stream, signals, cfg, queue_regime=reg, order_mode="limit")
        assert res.sanity_invalid_fills == 0
        assert res.n_signals > 0
