# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a quantitative momentum strategy project for the **LSEG Workspace Portfolio Competition 2025**. The sole source file is `LSEG_FINAL_STRAT.ipynb`, a Jupyter notebook containing three strategy variants executed sequentially.

**Universe:** Russell 1000 stocks with ESG score ≥ 50
**Strategy:** Cross-sectional momentum (26-week lookback), 2-week rebalance, top-15 equal-weighted portfolio
**Data source:** Refinitiv LSEG API (`refinitiv.data`) + local FX CSV file

## Running the Notebook

There is no build system. Execute cells in order using Jupyter:

```bash
jupyter notebook LSEG_FINAL_STRAT.ipynb
```

**Prerequisites before running any cell:**
1. Refinitiv session must be authenticated (`rd.open_session()` is called inside each cell)
2. Local FX file must exist at the path referenced in Cells 1 & 2: `Price History_20260118_1508.csv` (USD/EUR rates, exported from Refinitiv)
3. Dependencies: `refinitiv.data`, `pandas`, `numpy`

## Architecture: Three Notebook Cells

Each cell is a self-contained, runnable strategy variant — they share the same pipeline structure but differ in key overlays:

| Cell | Name | Key Differentiator | Output |
|------|------|--------------------|--------|
| 0 | Clean / Research | Optional sector neutralization, ESG overlay, vol scaling | `momentum_holdings_LIVE_TOP15.csv`, `momentum_weekly_returns_best.csv` |
| 1 | Production + FX | Transaction costs (Lightyear brokerage), EUR conversion via local FX CSV | Net EUR return series |
| 2 | 100% Invested | No volatility scaling (always fully invested), same costs as Cell 1 | Net EUR return series |

## Data Pipeline (All Variants)

```
Russell 1000 (rd.get_data "0#.RUI")
  → Filter ESG ≥ 50
  → Fetch daily prices in batches of 60 instruments (robust_history)
  → Resample to weekly (W-FRI), forward-fill up to 2 weeks
  → Cross-sectional momentum score (engine_momentum_from_LS)
  → Top 15 ranked, equal-weight capped at 10%, shift 1 week lag
  → [Cell 1, 2] Apply transaction costs + FX to EUR
  → Output CSVs / performance stats
```

## Key Functions

- `robust_history()` — chunked Refinitiv data fetch (60 instruments/batch) with retries
- `engine_momentum_from_LS()` — cross-sectional momentum signal calculation
- `build_weights_topN()` — equal-weight top-N with 10% cap and 1-period execution lag
- `load_local_fx_smart()` — parses the local FX CSV (handles metadata header rows) [Cell 1, 2]
- `apply_net_eur_returns()` — deducts Lightyear brokerage costs and converts USD → EUR [Cell 1, 2]
- `ann_stats()` — prints annualized Sharpe, CAGR, max drawdown

## Key Parameters (Hardcoded)

```python
LOOKBACK_WEEKS = 26       # momentum signal window
SKIP_WEEKS = 1            # execution lag
REBAL_EVERY = 2           # rebalance frequency in weeks
TOP_N = 15                # portfolio size
MAX_WEIGHT = 0.10         # per-name cap
ESG_MIN = 50              # ESG filter threshold
BATCH_SIZE = 60           # instruments per Refinitiv request
MIN_COVERAGE = 0.80       # data quality filter (recent period)
```

## Transaction Cost Model (Cells 1 & 2)

Lightyear brokerage structure applied per-trade per-name:
- Fee: 0.10% of trade value
- Minimum: $0.10 USD per trade
- Maximum: $1.00 USD per trade

Costs are deducted from weekly returns on rebalance weeks only.
