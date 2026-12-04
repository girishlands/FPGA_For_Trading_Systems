"""Phase 2 tests: ReferenceOrderBook, HardwareOrderBook, BookEquivalenceChecker, and edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from lob_fpga_sim.data.loaders import load_unified_stream
from lob_fpga_sim.data.synthetic_flow import HawkesRegimeConfig, generate_hawkes_stream
from lob_fpga_sim.lob.checker import BookEquivalenceChecker
from lob_fpga_sim.lob.events import Event, EventType, Side
from lob_fpga_sim.lob.hw_book import HardwareOrderBook
from lob_fpga_sim.lob.reference_book import BookState, ReferenceOrderBook


def test_unknown_oid_cancel_and_duplicate_oid() -> None:
    ref = ReferenceOrderBook()
    hw = HardwareOrderBook(depth_levels=5, bram_levels=0, max_orders=16)

    events = [
        Event(ts=1, event_type=EventType.ADD, side=Side.BID, px_ticks=100, qty_lots=10, oid=101),
        # Duplicate OID
        Event(ts=2, event_type=EventType.ADD, side=Side.BID, px_ticks=100, qty_lots=99, oid=101),
        # Unknown OID cancel
        Event(ts=3, event_type=EventType.CANCEL, side=Side.BID, px_ticks=100, qty_lots=5, oid=999),
        # Valid partial cancel
        Event(ts=4, event_type=EventType.CANCEL, side=Side.BID, px_ticks=100, qty_lots=4, oid=101),
    ]
    res = BookEquivalenceChecker(ref, hw).run(events)
    assert res.match_rate == 1.0
    assert ref.counters.duplicate_oids == 1
    assert hw.counters.duplicate_oid_drops == 1
    assert ref.counters.unknown_oid_cancels == 1
    assert hw.counters.unknown_oid_cancels == 1
    assert ref.best_bid() == (100, 6)
    assert hw.best_bid() == (100, 6)


def test_empty_side_and_book_reset() -> None:
    ref = ReferenceOrderBook()
    hw = HardwareOrderBook(depth_levels=5, bram_levels=16, max_orders=16)

    events = [
        Event(ts=1, event_type=EventType.ADD, side=Side.BID, px_ticks=100, qty_lots=10, oid=1),
        Event(ts=2, event_type=EventType.CANCEL, side=Side.BID, px_ticks=100, qty_lots=10, oid=1),
    ]
    res = BookEquivalenceChecker(ref, hw).run(events)
    assert res.match_rate == 1.0
    assert ref.best_bid() is None
    assert ref.best_ask() is None
    assert hw.best_bid() is None
    assert hw.best_ask() is None

    ref.apply(Event(ts=3, event_type=EventType.ADD, side=Side.ASK, px_ticks=105, qty_lots=20, oid=2))
    hw.apply(Event(ts=3, event_type=EventType.ADD, side=Side.ASK, px_ticks=105, qty_lots=20, oid=2))
    ref.reset()
    hw.reset()
    assert ref.state == BookState.UNSYNCED
    assert hw.state == BookState.UNSYNCED
    assert ref.top_n(5) == ([], [])
    assert hw.top_n(5) == ([], [])


def test_price_beyond_tracked_depth_policies() -> None:
    # Mode 1: pure N=3 register drop_and_count -> counts drops & sets degraded on underflow
    hw_drop = HardwareOrderBook(
        depth_levels=3, bram_levels=0, max_orders=16, out_of_depth_policy="drop_and_count"
    )
    for idx, px in enumerate([100, 99, 98, 97], start=1):
        hw_drop.apply(Event(ts=idx, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=px, qty_lots=10))
    assert hw_drop.counters.out_of_depth_updates == 1
    assert hw_drop.counters.out_of_depth_drops == 1
    assert hw_drop.degraded is False
    # Deleting a top-3 level underflows while drops occurred -> degraded!
    hw_drop.apply(Event(ts=5, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=100, qty_lots=0))
    assert hw_drop.degraded is True

    # Mode 2: bram_spill_promote -> level 97 promoted cleanly to match ReferenceOrderBook
    ref = ReferenceOrderBook()
    hw_bram = HardwareOrderBook(
        depth_levels=3, bram_levels=32, max_orders=16, out_of_depth_policy="bram_spill_promote"
    )
    stream = [
        Event(ts=1, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=100, qty_lots=10),
        Event(ts=2, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=99, qty_lots=10),
        Event(ts=3, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=98, qty_lots=10),
        Event(ts=4, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=97, qty_lots=10),
        Event(ts=5, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=100, qty_lots=0),
    ]
    res = BookEquivalenceChecker(ref, hw_bram).run(stream)
    assert res.match_rate == 1.0
    assert hw_bram.counters.bram_promotions == 1
    assert hw_bram.degraded is False


def test_gap_handling_and_resync() -> None:
    ref = ReferenceOrderBook(market_type="spot")
    hw = HardwareOrderBook(depth_levels=5, bram_levels=32, max_orders=16, market_type="spot")

    events = [
        # Stale diff before snapshot
        Event(ts=1, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=100, qty_lots=5, first_update_id=90, final_update_id=95),
        # Snapshot uid=100
        Event(ts=2, event_type=EventType.SNAPSHOT, final_update_id=100, bids=((100, 10),), asks=((102, 10),)),
        # Stale diff u <= 100 (dropped)
        Event(ts=3, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=100, qty_lots=99, first_update_id=96, final_update_id=100),
        # Bridging diff U=101 <= 101 <= u=105
        Event(ts=4, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=100, qty_lots=15, first_update_id=101, final_update_id=105),
        # Gap! U=110 != 106 -> INVALID, halt_signals=True
        Event(ts=5, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=100, qty_lots=25, first_update_id=110, final_update_id=112),
        # Ignored diff while INVALID
        Event(ts=6, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=100, qty_lots=30, first_update_id=113, final_update_id=115),
        # Resync snapshot uid=200
        Event(ts=7, event_type=EventType.SNAPSHOT, final_update_id=200, bids=((101, 20),), asks=((103, 20),)),
        # Bridge diff U=200 <= 201 <= u=205
        Event(ts=8, event_type=EventType.BOOK_LEVEL_SET, side=Side.ASK, px_ticks=103, qty_lots=25, first_update_id=200, final_update_id=205),
    ]

    for i, ev in enumerate(events):
        ref.apply(ev)
        hw.apply(ev)
        assert ref.state == hw.state
        assert ref.top_n(5) == hw.top_n(5)
        if i == 4:
            assert ref.state == BookState.INVALID
            assert ref.halt_signals is True
            assert hw.halt_signals is True
        if i == 7:
            assert ref.state == BookState.VALID
            assert ref.halt_signals is False
            assert hw.halt_signals is False

    assert ref.counters.sequence_gaps == 1
    assert hw.counters.sequence_gaps == 1


def test_order_table_exhaustion() -> None:
    hw = HardwareOrderBook(depth_levels=5, bram_levels=16, max_orders=4)
    for oid in range(1, 7):
        hw.apply(Event(ts=oid, event_type=EventType.ADD, side=Side.BID, px_ticks=100, qty_lots=10, oid=oid))
    assert hw.counters.order_table_full_drops == 2
    assert hw.degraded is True
    assert hw.best_bid() == (100, 40)


def test_equivalence_on_hawkes_and_real_binance_slice() -> None:
    # Hawkes all 4 regimes
    for regime in ("calm", "volatile", "thin_book", "flash_crash"):
        stream = generate_hawkes_stream(HawkesRegimeConfig(name=regime, duration_sec=2.0, seed=11))
        ref = ReferenceOrderBook()
        hw = HardwareOrderBook(depth_levels=20, bram_levels=1024, max_orders=4096)
        res = BookEquivalenceChecker(ref, hw).run(stream)
        assert res.match_rate == 1.0, f"Hawkes {regime} mismatch: {res.first_divergence}"
        assert res.hw_degraded is False

    archive = Path("archive")
    if (archive / "trades_20260418.parquet").exists():
        # Load ~75k events (>60s so at least 1 periodic snapshot is verified!)
        stream = load_unified_stream(
            trades_path=archive / "trades_20260418.parquet",
            diffs_path=archive / "orderbook_diffs_20260418.parquet",
            snapshots_path=archive / "orderbook_snapshots_20260418.parquet",
            max_events=75_000,
        )
        ref = ReferenceOrderBook(market_type="spot")
        hw = HardwareOrderBook(depth_levels=20, bram_levels=4096, max_orders=4096, market_type="spot")
        res = BookEquivalenceChecker(ref, hw).run(stream)
        assert res.match_rate == 1.0, f"Real data divergence: {res.first_divergence}"
        assert res.snapshot_match_rate == 1.0
        assert res.snapshots_verified >= 1
        assert res.hw_degraded is False
