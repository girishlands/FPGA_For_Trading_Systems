# Phase 0: Data Audit Report

## Overview
- **Symbols**: BTCUSDT
- **Detected Market Type**: `spot`
- **Schema Valid**: `True`
- **Row Counts**: trades = `1,941,077`, diffs = `863,904`, snapshots = `1,434`

## Time Ranges & Resolution
- **Trades**: `2026-04-18 00:00:00.011000+00:00` to `2026-04-18 23:59:59.766000+00:00` (granularity: `ms (1e6 ns)`)
- **Depth Diffs**: `2026-04-18 00:00:00.014000+00:00` to `2026-04-18 23:59:59.914000+00:00` (granularity: `ms (1e6 ns)`)
- **Snapshots**: `2026-04-18 00:00:00.834663+00:00` to `2026-04-18 23:59:30.870659+00:00`

## Schemas & Dtypes
### Trades
```json
{
  "time": "timestamp[ns, tz=UTC]",
  "symbol": "string",
  "trade_id": "int64",
  "price": "double",
  "qty": "double",
  "buyer_order_id": "null",
  "seller_order_id": "null",
  "is_buyer_maker": "bool",
  "received_at": "timestamp[ns, tz=UTC]"
}
```
### Depth Diffs
```json
{
  "time": "timestamp[ns, tz=UTC]",
  "symbol": "string",
  "first_update_id": "int64",
  "final_update_id": "int64",
  "bids": "string",
  "asks": "string",
  "received_at": "timestamp[ns, tz=UTC]"
}
```
### Snapshots
```json
{
  "time": "timestamp[ns, tz=UTC]",
  "symbol": "string",
  "last_update_id": "int64",
  "bids": "string",
  "asks": "string",
  "received_at": "timestamp[ns, tz=UTC]"
}
```

## Data Integrity Checks
| Check | Value |
| --- | ---: |
| Duplicate `trade_id`s | 0 |
| `trade_id` gap events | 349 |
| Missing `trade_id`s total | 58665 |
| Trades non-monotonic `time` | 0 |
| Diffs non-monotonic `time` | 0 |
| Diffs non-monotonic `received_at` | 0 |
| Trades price <= 0 | 0 |
| Trades qty <= 0 | 0 |
| Diffs strict sequence gaps (`U > prev_u + 1`) | 1 |
| Diffs sequence overlaps (`U <= prev_u`) | 0 |
| Diffs inverted update IDs (`U > u`) | 0 |
| Diffs negative qty (sampled) | 0 |
| Diffs price <= 0 (sampled) | 0 |
| Crossed snapshots (`best_bid >= best_ask`) | 0 |
| Unbridgeable snapshots | 0 |
| Max price residual from tick `0.01` | 9.31e-12 |
| Max qty residual from step `1e-05` | 7.45e-14 |

## Spot vs Futures Notes
- Detected market_type=spot (diff schema has `first_update_id`/`final_update_id`, no `pu` column).
- Trades have `buyer_order_id=null` and `seller_order_id=null` (no L3 order IDs) and no `quote_qty` column (computable as price * qty).
- Spot sync rule: first diff after snapshot satisfies U <= last_update_id + 1 <= u; subsequent diffs satisfy U == prev_u + 1 (whereas Futures uses pu == prev_u).
- Timestamps in parquet are `timestamp[ns, tz=UTC]`: trades `time` granularity=ms (1e6 ns), diffs `time` granularity=ms (1e6 ns), `received_at` is microsecond-level.

## Summary & Caveats
- All timestamps in the parquet files are UTC nanoseconds (`timestamp[ns, tz=UTC]`), with exchange event `time` quantized to 1 ms (`ms (1e6 ns)`) on trades and diffs.
- Because depth diffs arrive on ~100 ms cadence while trades arrive at 1 ms cadence, latency sweeps finer than ~1 ms cannot observe sub-millisecond order-book changes in this dataset (explicitly noted for Phase 5).
- Only 1 UTC day (`2026-04-18`) of `BTCUSDT` is present in `archive/`. Walk-forward splits in Phase 3 will split chronologically by intra-day time blocks (while preserving the strict embargo gap >= H) and document the single-day scope.
