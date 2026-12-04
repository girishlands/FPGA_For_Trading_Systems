"""Phase 2 verification: book equivalence across real data and all Hawkes synthetic regimes."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from lob_fpga_sim.data.synthetic_flow import HawkesRegimeConfig, generate_hawkes_stream
from lob_fpga_sim.lob.checker import BookEquivalenceChecker, EquivalenceResult
from lob_fpga_sim.lob.events import Event, EventType
from lob_fpga_sim.lob.hw_book import HardwareOrderBook
from lob_fpga_sim.lob.l3_synth import L3SynthConfig, L3Synthesizer
from lob_fpga_sim.lob.reference_book import ReferenceOrderBook


def verify_book_equivalence(
    real_stream: list[Event],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run ReferenceOrderBook vs HardwareOrderBook equivalence on real and synthetic streams."""
    book_cfg = cfg["book"]
    market_type = cfg["data"].get("market_type", "spot")
    depth = int(book_cfg["hw_depth_levels"])
    bram = int(book_cfg.get("hw_bram_levels", 4096))
    max_orders = int(book_cfg["hw_max_orders"])
    policy = book_cfg.get("out_of_depth_policy", "bram_spill_promote")

    results: dict[str, Any] = {}

    def _run_one(label: str, stream: list[Event]) -> EquivalenceResult:
        ref = ReferenceOrderBook(market_type=market_type)
        hw = HardwareOrderBook(
            depth_levels=depth,
            bram_levels=bram,
            max_orders=max_orders,
            market_type=market_type,
            out_of_depth_policy=policy,
        )
        res = BookEquivalenceChecker(ref, hw).run(stream)
        d = asdict(res)
        if res.first_divergence is not None:
            d["first_divergence"] = {
                "event_index": res.first_divergence.event_index,
                "event_type": res.first_divergence.event.event_type.name,
                "ts": res.first_divergence.event.ts,
                "ref_state": res.first_divergence.ref_state,
                "hw_state": res.first_divergence.hw_state,
            }
        results[label] = d
        return res

    _run_one("real_l2", real_stream)

    # Also test synthetic Hawkes regimes (both L2 and L3-synthesized streams)
    hawkes_cfg = cfg.get("hawkes", {})
    base_px = int(hawkes_cfg.get("base_price_ticks", 7707200))
    seed = int(hawkes_cfg.get("seed", 1234))
    for r_name, r_params in hawkes_cfg.get("regimes", {}).items():
        h_cfg = HawkesRegimeConfig(
            name=r_name,
            duration_sec=float(r_params.get("duration_sec", 5.0)),
            mu_add=float(r_params.get("mu_add", 12.0)),
            mu_cancel=float(r_params.get("mu_cancel", 10.0)),
            mu_trade=float(r_params.get("mu_trade", 4.0)),
            alpha=float(r_params.get("alpha", 0.3)),
            beta=float(r_params.get("beta", 2.0)),
            spread_ticks=int(r_params.get("spread_ticks", 2)),
            levels=int(r_params.get("levels", 25)),
            base_price_ticks=base_px,
            seed=seed,
        )
        h_stream = generate_hawkes_stream(h_cfg)
        _run_one(f"hawkes_{r_name}_l2", h_stream)

        # Also check L3-synthesized event stream equivalence (with sufficient order table)
        h_no_snap = [
            Event(
                ts=e.ts,
                event_type=e.event_type,
                side=e.side,
                px_ticks=e.px_ticks,
                qty_lots=e.qty_lots,
                is_synthetic=e.is_synthetic,
                trade_id=e.trade_id,
                is_buyer_maker=e.is_buyer_maker,
                source_priority=e.source_priority,
                seq_id=e.seq_id,
                sub_seq=e.sub_seq,
            )
            for e in h_stream
            if e.event_type != e.event_type.SNAPSHOT
        ]
        l3_clean = L3Synthesizer(L3SynthConfig(seed=int(cfg["experiment"]["seed"]))).process_stream(h_no_snap)
        ref_l3 = ReferenceOrderBook(market_type=market_type)
        hw_l3 = HardwareOrderBook(
            depth_levels=depth,
            bram_levels=bram,
            max_orders=max(max_orders, 16384),
            market_type=market_type,
            out_of_depth_policy=policy,
        )
        res_l3 = BookEquivalenceChecker(ref_l3, hw_l3).run(l3_clean)
        results[f"hawkes_{r_name}_l3"] = {
            "events_checked": res_l3.events_checked,
            "matches": res_l3.matches,
            "mismatches": res_l3.mismatches,
            "match_rate": res_l3.match_rate,
            "hw_degraded": res_l3.hw_degraded,
        }

    overall_match = min(v["match_rate"] for v in results.values())
    return {
        "overall_min_match_rate": overall_match,
        "regimes": results,
    }
