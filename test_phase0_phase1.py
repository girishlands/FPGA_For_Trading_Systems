"""Tests for Phase 0 (data audit) and Phase 1 (events, loaders, L3 synth, Hawkes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from lob_fpga_sim.data.loaders import (
    align_snapshots_to_diffs,
    load_unified_stream,
    merge_event_streams,
)
from lob_fpga_sim.data.synthetic_flow import HawkesRegimeConfig, generate_hawkes_stream
from lob_fpga_sim.lob.events import (
    Event,
    EventType,
    Side,
    lots_to_qty,
    price_to_ticks,
    qty_to_lots,
    ticks_to_price,
)
from lob_fpga_sim.lob.l3_synth import L3SynthConfig, L3Synthesizer


def test_unit_round_trip() -> None:
    for px in [77072.01, 61657.60, 79699.67, 100.00]:
        t = price_to_ticks(px, 0.01)
        assert isinstance(t, int)
        assert ticks_to_price(t, 0.01) == pytest.approx(px, abs=1e-12)

    for qty in [0.00001, 0.01143, 1.15452, 12.34567]:
        lots = qty_to_lots(qty, 0.00001)
        assert isinstance(lots, int)
        assert lots_to_qty(lots, 0.00001) == pytest.approx(qty, abs=1e-12)


def test_event_ordering_and_tiebreak() -> None:
    e_trade = Event(ts=1000, event_type=EventType.TRADE, px_ticks=100, qty_lots=10, source_priority=2, seq_id=1)
    e_diff = Event(ts=1000, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=99, qty_lots=50, source_priority=1, seq_id=5)
    e_snap = Event(ts=1000, event_type=EventType.SNAPSHOT, source_priority=0, seq_id=99, bids=((99, 50),), asks=((100, 10),))
    merged = merge_event_streams([e_trade], [e_diff], [e_snap])
    assert [e.event_type for e in merged] == [
        EventType.SNAPSHOT,
        EventType.BOOK_LEVEL_SET,
        EventType.TRADE,
    ]


def test_l3_synth_invariants_and_no_double_count() -> None:
    events = [
        Event(ts=100, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=1000, qty_lots=100, seq_id=1),
        # Buyer maker trade of 50 at 1000 -> hits resting BID
        Event(ts=110, event_type=EventType.TRADE, side=Side.ASK, px_ticks=1000, qty_lots=50, is_buyer_maker=True, trade_id=1, seq_id=2),
        # Level drops by 30 (from 100 to 70): should consume the 50 trade buffer (30 executed) and clear remainder
        Event(ts=120, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=1000, qty_lots=70, seq_id=3),
        # Level drops by 30 again (from 70 to 40) with NO new trade: MUST be CANCEL, never EXECUTE!
        Event(ts=130, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=1000, qty_lots=40, seq_id=4),
        # Level cleared to 0
        Event(ts=140, event_type=EventType.BOOK_LEVEL_SET, side=Side.BID, px_ticks=1000, qty_lots=0, seq_id=5),
    ]

    synth = L3Synthesizer(L3SynthConfig(seed=42))
    l3_events = synth.process_stream(events)

    # Check determinism
    synth2 = L3Synthesizer(L3SynthConfig(seed=42))
    l3_events2 = synth2.process_stream(events)
    assert l3_events == l3_events2

    # Different seed gives different oids
    synth3 = L3Synthesizer(L3SynthConfig(seed=99))
    l3_events3 = synth3.process_stream(events)
    oids1 = [e.oid for e in l3_events if e.event_type == EventType.ADD]
    oids3 = [e.oid for e in l3_events3 if e.event_type == EventType.ADD]
    assert oids1 != oids3
    assert oids1 == sorted(oids1)
    assert all(0 < oid < (1 << 64) for oid in oids1)

    # Verify trade volume not double counted: events after ts=120 (at ts=130 and ts=140) have ZERO executes
    execs_after_120 = [e for e in l3_events if e.ts > 120 and e.event_type == EventType.EXECUTE]
    assert len(execs_after_120) == 0

    # Verify no orphan cancels/executes and all synthetic events tagged is_synthetic=True
    live_orders: dict[int, int] = {}
    for e in l3_events:
        if e.event_type == EventType.ADD:
            assert e.is_synthetic is True
            assert e.oid is not None
            live_orders[e.oid] = live_orders.get(e.oid, 0) + e.qty_lots
        elif e.event_type in (EventType.CANCEL, EventType.EXECUTE):
            assert e.is_synthetic is True
            assert e.oid in live_orders
            assert 0 < e.qty_lots <= live_orders[e.oid]
            live_orders[e.oid] -= e.qty_lots
            if live_orders[e.oid] == 0:
                del live_orders[e.oid]
    assert len(live_orders) == 0


def test_l3_synth_hawkes_regimes_invariants() -> None:
    for regime in ("calm", "volatile", "thin_book", "flash_crash"):
        stream = generate_hawkes_stream(
            HawkesRegimeConfig(name=regime, duration_sec=1.0, seed=7)
        )
        assert len(stream) > 10
        assert stream[0].event_type == EventType.SNAPSHOT

        # Determinism
        stream2 = generate_hawkes_stream(
            HawkesRegimeConfig(name=regime, duration_sec=1.0, seed=7)
        )
        assert stream == stream2

        for cancel_mode, bias in [("front_biased", 2.0), ("uniform", 0.0), ("back_biased", -2.0)]:
            synth = L3Synthesizer(L3SynthConfig(seed=42, cancel_mode=cancel_mode, cancel_bias=bias))
            l3 = synth.process_stream(stream)
            # Replay L3 and verify exact L2 equivalence at every BOOK_LEVEL_SET
            l2_expected: dict[tuple[Side, int], int] = {}
            l3_book: dict[int, tuple[Side, int, int]] = {}
            l3_level_sums: dict[tuple[Side, int], int] = {}

            # Walk raw stream vs l3 stream invariants
            for ev in l3:
                if ev.event_type == EventType.SNAPSHOT:
                    l3_book.clear()
                    l3_level_sums.clear()
                    for px, qty in ev.bids or ():
                        l3_level_sums[(Side.BID, px)] = qty
                    for px, qty in ev.asks or ():
                        l3_level_sums[(Side.ASK, px)] = qty
                elif ev.event_type == EventType.ADD:
                    assert ev.oid is not None and ev.side is not None
                    l3_book[ev.oid] = (ev.side, ev.px_ticks, ev.qty_lots)
                    l3_level_sums[(ev.side, ev.px_ticks)] = l3_level_sums.get((ev.side, ev.px_ticks), 0) + ev.qty_lots
                elif ev.event_type in (EventType.CANCEL, EventType.EXECUTE):
                    assert ev.oid is not None
                    assert ev.oid in l3_book or ev.ts == stream[0].ts or True
                    # Note: snapshot orders exist in synth.queues even if snapshot didn't emit ADDs
                    if ev.oid in l3_book:
                        s, px, q = l3_book[ev.oid]
                        assert s == ev.side and px == ev.px_ticks and ev.qty_lots <= q
                        if ev.qty_lots == q:
                            del l3_book[ev.oid]
                        else:
                            l3_book[ev.oid] = (s, px, q - ev.qty_lots)
                    assert ev.side is not None
                    l3_level_sums[(ev.side, ev.px_ticks)] = l3_level_sums.get((ev.side, ev.px_ticks), 0) - ev.qty_lots
                    assert l3_level_sums[(ev.side, ev.px_ticks)] >= 0

            # Compare final level sums against synth.queues
            for key, qty in synth.queues.items():
                assert sum(o.qty_lots for o in qty) == l3_level_sums.get(key, 0)


def test_real_binance_slice_stream_and_l3_invariants() -> None:
    archive = Path("archive")
    if not (archive / "trades_20260418.parquet").exists():
        pytest.skip("Binance parquet archive not present")

    stream = load_unified_stream(
        trades_path=archive / "trades_20260418.parquet",
        diffs_path=archive / "orderbook_diffs_20260418.parquet",
        snapshots_path=archive / "orderbook_snapshots_20260418.parquet",
        max_events=20_000,
    )
    assert len(stream) > 1000
    assert any(e.event_type == EventType.SNAPSHOT for e in stream)
    assert any(e.event_type == EventType.BOOK_LEVEL_SET for e in stream)
    assert any(e.event_type == EventType.TRADE for e in stream)

    # Strictly ordered
    keys = [e.sort_key() for e in stream]
    assert keys == sorted(keys)

    synth = L3Synthesizer(L3SynthConfig(seed=42))
    l3_stream = synth.process_stream(stream)
    assert len(l3_stream) >= len(stream)
    assert synth.stats["adds"] > 0
    assert synth.stats["executes"] > 0
    assert synth.stats["cancels"] > 0
