"""Phase 5 latency sweep and queue-sensitivity robustness evaluation."""

from __future__ import annotations

from dataclasses import asdict
import logging
from typing import Any

import numpy as np

from lob_fpga_sim.lob.events import Event, EventType
from lob_fpga_sim.sim.backtest import BacktestResult, run_event_backtest

logger = logging.getLogger(__name__)

STANDARD_SWEEP_NS: list[int] = [
    0,
    50,
    100,
    500,
    1_000,
    5_000,
    10_000,
    50_000,
    1_000_000,
    10_000_000,
]


def _detect_book_resolution_ns(events: list[Event]) -> int:
    book_ts = [e.ts for e in events if e.event_type == EventType.BOOK_LEVEL_SET]
    if len(book_ts) < 2:
        return 1_000_000
    diffs = np.diff(np.unique(book_ts))
    pos = diffs[diffs > 0]
    if pos.size == 0:
        return 1_000_000
    return int(np.min(pos))


def run_latency_sweep_and_queue_sensitivity(
    events: list[Event],
    fp32_signals: dict[int, tuple[int, float]],
    int_signals: dict[int, tuple[int, float]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Sweep latencies adjusted to data resolution and compare FP32 vs quantized INT + queue regimes."""
    res_ns = _detect_book_resolution_ns(events)
    if res_ns >= 1_000_000:
        # Data is >= 1ms resolution: sub-ms delays resolve identically on discrete 1ms timestamps;
        # truncate sub-ms grid points to [0] + ms-scale range and document honestly.
        sweep_ns = [0, 1_000_000, 10_000_000, 100_000_000, 500_000_000, 1_000_000_000]
        res_note = (
            f"Book diff timestamps have min spacing {res_ns / 1e6:.2f} ms (1 ms resolution). "
            "Sub-millisecond sweep points (50ns..50us) are coarser than data granularity and truncated; "
            "sweeping [0ms, 1ms, 10ms, 100ms, 500ms, 1000ms]."
        )
    else:
        sweep_ns = list(STANDARD_SWEEP_NS)
        res_note = f"Sub-millisecond event resolution ({res_ns} ns); full standard sweep applied."

    fp32_curve: list[dict[str, Any]] = []
    int_curve: list[dict[str, Any]] = []

    for d_ns in sweep_ns:
        r_fp = run_event_backtest(
            events, fp32_signals, cfg, queue_regime="base", order_mode="market", override_delay_ns=d_ns
        )
        r_int = run_event_backtest(
            events, int_signals, cfg, queue_regime="base", order_mode="market", override_delay_ns=d_ns
        )
        fp32_curve.append({
            "delay_ns": d_ns,
            "gross_pnl_usd": r_fp.gross_pnl_usd,
            "net_pnl_usd": r_fp.net_pnl_usd,
            "sharpe_net": r_fp.sharpe_net,
            "hit_rate": r_fp.hit_rate,
            "n_fills": r_fp.n_fills,
        })
        int_curve.append({
            "delay_ns": d_ns,
            "gross_pnl_usd": r_int.gross_pnl_usd,
            "net_pnl_usd": r_int.net_pnl_usd,
            "sharpe_net": r_int.sharpe_net,
            "hit_rate": r_int.hit_rate,
            "n_fills": r_int.n_fills,
        })

    # Compute break-even latency (first delay where net PnL <= 0 after being > 0)
    breakeven_ns: int | None = None
    if int_curve and int_curve[0]["net_pnl_usd"] > 0:
        for pt in int_curve[1:]:
            if pt["net_pnl_usd"] <= 0:
                breakeven_ns = int(pt["delay_ns"])
                break

    # Synthetic-queue sensitivity across optimistic / base / pessimistic (limit order mode)
    queue_results: dict[str, Any] = {}
    for q_reg in ("optimistic", "base", "pessimistic"):
        res = run_event_backtest(
            events, int_signals, cfg, queue_regime=q_reg, order_mode="limit"
        )
        d = asdict(res)
        d.pop("equity_curve_ts", None)
        d.pop("equity_curve_net", None)
        queue_results[q_reg] = d

    net_pnls = [queue_results[k]["net_pnl_usd"] for k in ("optimistic", "base", "pessimistic")]
    signs = [1 if p > 0 else (-1 if p < 0 else 0) for p in net_pnls]
    queue_flips_sign = len(set(signs)) > 1
    queue_spread_usd = max(net_pnls) - min(net_pnls)

    # Configured HW latency run (market mode, base)
    hw_market_res = run_event_backtest(events, int_signals, cfg, queue_regime="base", order_mode="market")
    hw_market_dict = asdict(hw_market_res)
    hw_market_dict.pop("equity_curve_ts", None)
    hw_market_dict.pop("equity_curve_net", None)

    return {
        "data_resolution_ns": res_ns,
        "data_resolution_note": res_note,
        "fp32_latency_curve": fp32_curve,
        "int_latency_curve": int_curve,
        "breakeven_latency_ns": breakeven_ns,
        "hw_configured_market": hw_market_dict,
        "queue_sensitivity_limit": queue_results,
        "queue_net_pnl_spread_usd": float(queue_spread_usd),
        "queue_robust": not queue_flips_sign,
        "queue_caveat": (
            "Order IDs and queue positions are synthetic; queue-dependent results are assumption-bound."
        ),
    }
