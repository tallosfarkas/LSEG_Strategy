"""
===============================================================================
LSEG DATA DOWNLOADER — ESG + Risk-Managed Momentum + Personal Portfolio
===============================================================================
Uses `lseg.data` (NOT deprecated `refinitiv.data`).

Downloads:
  A) Momentum strategy data (Russell 1000, ESG, benchmark)
  B) Personal portfolio ETF prices (from trade history)
  C) Multi-currency FX rates (EUR/USD, CHF/EUR, PLN/EUR)

Environment:
    pip install lseg.data
    pip install "numpy<2.0" "pandas>=2.1,<2.3"

Author: Farkas Tallos | WU Vienna
===============================================================================
"""

import time
import numpy as np
import pandas as pd
from datetime import date

# ─── LSEG Session ───────────────────────────────────────────────────────────
import lseg.data as ld
ld.open_session()

# ─── CONFIG ─────────────────────────────────────────────────────────────────
START_DATE = "2014-06-01"   # warmup for 26w lookback + 26w vol window
END_DATE   = date.today().isoformat()
HIST_CHUNK = 50
SLEEP_SEC  = 0.15
ESG_YEARS  = list(range(2014, date.today().year + 1))
OUTPUT_DIR = ""

# ─── PORTFOLIO ETFs ─────────────────────────────────────────────────────────
# RICs from your Lightyear trade history (settled trades only)
PORTFOLIO_RICS = [
    "UBUD.DE",          # UBS Solactive Gold Miners (EUR on Xetra)
    "IXN.N",            # iShares Global Tech (USD on NYSE)
    "IXG.N",            # iShares Global Financials (USD on NYSE) — sold but need history
    "ETFBW20TR.WA",     # BETA ETF WIG20TR (PLN on Warsaw)
    "SEML.L",           # iShares EM Local Govt Bond (try London listing)
    "EUNB.DE",          # iShares EM Local Govt Bond (try Xetra listing)
    "VFEM.DE",          # Vanguard FTSE EM (EUR on Xetra)
    "SWICHA.S",         # UBS MSCI Switzerland (CHF on SIX)
    "IXP.N",            # iShares Global Comm Services (USD on NYSE)
    "EUNH.DE",          # iShares Core EUR Govt Bond (EUR on Xetra)
    "CEMR.DE",          # iShares Edge MSCI Europe Momentum (EUR on Xetra)
]
# Note: SEMLEUR=INAV from your broker is an iNAV indicator, not a tradeable RIC.
# We try SEML.L and EUNB.DE as actual trading RICs. Check which one matches
# your purchase price (~38.97 EUR).

# FX pairs needed (all quoted as X per 1 EUR, for EUR-based investor)
FX_PAIRS = {
    "EURUSD": ["EUR=", "EURUSD=X"],          # EUR/USD
    "EURCHF": ["EURCHF=", "EURCHF=X"],        # EUR/CHF
    "EURPLN": ["EURPLN=", "EURPLN=X"],        # EUR/PLN
}

print(f"Download window: {START_DATE} → {END_DATE}")
print(f"ESG years: {ESG_YEARS[0]}–{ESG_YEARS[-1]}")
print(f"Portfolio ETFs: {len(PORTFOLIO_RICS)} RICs")
print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _try_history(batch, field, start, end):
    """Pull daily history for a batch of RICs."""
    h = ld.get_history(
        universe=batch, fields=[field],
        interval="daily", start=start, end=end
    )
    if h is None or h.empty:
        return pd.DataFrame()
    df = h.copy()
    if isinstance(df.index, pd.MultiIndex) and "Instrument" in df.index.names:
        df = df.unstack("Instrument")
        if isinstance(df.columns, pd.MultiIndex):
            df = (
                df[field]
                if field in df.columns.get_level_values(0)
                else df[df.columns.get_level_values(0)[0]]
            )
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
    df.columns = [str(c) for c in df.columns]
    return df


def _batch_retries(batch, start, end, fields=("TR.PriceClose", "TRDPRC_1"), retries=3):
    """Try multiple fields with retries; binary-split on total failure."""
    for field in fields:
        for attempt in range(retries):
            try:
                df = _try_history(batch, field, start, end)
                if df.shape[1] > 0:
                    return df, []
            except Exception:
                time.sleep(0.5 * (2 ** attempt))
    if len(batch) == 1:
        return pd.DataFrame(), batch
    mid = len(batch) // 2
    ldf, lf = _batch_retries(batch[:mid], start, end, fields, retries)
    rdf, rf = _batch_retries(batch[mid:], start, end, fields, retries)
    pieces = [d for d in (ldf, rdf) if not d.empty]
    out = pd.concat(pieces, axis=1) if pieces else pd.DataFrame()
    if not out.empty:
        out = out.loc[~out.index.duplicated(keep="first")]
        out = out.loc[:, ~out.columns.duplicated()]
    return out, lf + rf


def robust_history(universe, start, end, chunk=HIST_CHUNK):
    """Download daily prices for a large universe in chunks."""
    all_chunks, all_failed = [], []
    total = (len(universe) + chunk - 1) // chunk
    for i in range(0, len(universe), chunk):
        batch = universe[i : i + chunk]
        batch_num = i // chunk + 1
        print(f"  Batch {batch_num}/{total} ({len(batch)} RICs)...", end=" ", flush=True)
        df, failed = _batch_retries(batch, start, end)
        if not df.empty:
            all_chunks.append(df)
            print(f"OK ({df.shape[1]} cols)")
        else:
            print("EMPTY")
        all_failed.extend(failed)
        time.sleep(SLEEP_SEC)
    if all_chunks:
        wide = pd.concat(all_chunks, axis=1).sort_index()
        wide = wide.loc[~wide.index.duplicated(keep="first")]
        wide = wide.loc[:, ~wide.columns.duplicated()]
        wide = wide.apply(pd.to_numeric, errors="coerce")
        return wide, sorted(set(all_failed))
    return pd.DataFrame(), sorted(set(all_failed))


def download_fx(name, ric_candidates, start, end):
    """Download FX pair, trying multiple RIC candidates."""
    for ric in ric_candidates:
        try:
            fx = ld.get_history(
                universe=ric, fields=["BID", "ASK", "TRDPRC_1"],
                interval="daily", start=start, end=end,
            )
            if fx is not None and not fx.empty:
                fx.index = pd.to_datetime(fx.index)
                if "BID" in fx.columns and "ASK" in fx.columns:
                    fx["MID"] = (
                        pd.to_numeric(fx["BID"], errors="coerce")
                        + pd.to_numeric(fx["ASK"], errors="coerce")
                    ) / 2
                elif "TRDPRC_1" in fx.columns:
                    fx["MID"] = pd.to_numeric(fx["TRDPRC_1"], errors="coerce")
                return fx, ric
        except Exception as e:
            print(f"    ⚠ {ric}: {e}")
    return None, None


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: RUSSELL 1000 CONSTITUENTS
# ═══════════════════════════════════════════════════════════════════════════
print("\n[1/8] Resolving Russell 1000 constituents...")

chain_df = ld.get_data(universe="0#.RUI", fields=["TR.RIC"])
universe_rics = sorted(chain_df["Instrument"].astype(str).unique().tolist())
print(f"  → {len(universe_rics)} instruments")

pd.DataFrame({"RIC": universe_rics}).to_csv(
    f"{OUTPUT_DIR}russell1000_constituents.csv", index=False
)
print("  ✓ russell1000_constituents.csv")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: COMPANY METADATA
# ═══════════════════════════════════════════════════════════════════════════
print("\n[2/8] Pulling company metadata...")

META_FIELDS = [
    "TR.CommonName",
    "TR.TRBCEconomicSector",
    "TR.TRBCBusinessSector",
    "TR.TRBCIndustry",
    "TR.TRESGScore",
    "TR.TRESGCScore",
    "TR.EnvironmentPillarScore",
    "TR.SocialPillarScore",
    "TR.GovernancePillarScore",
    "TR.CompanyMarketCap",
    "TR.ISSUERCountry",
]

meta_chunks = []
for i in range(0, len(universe_rics), HIST_CHUNK):
    batch = universe_rics[i : i + HIST_CHUNK]
    try:
        chunk = ld.get_data(universe=batch, fields=META_FIELDS)
        if chunk is not None and not chunk.empty:
            meta_chunks.append(chunk)
    except Exception as e:
        print(f"  ⚠ Batch {i} failed: {e}")
    time.sleep(SLEEP_SEC)

meta = pd.concat(meta_chunks, ignore_index=True) if meta_chunks else pd.DataFrame()

COL_RENAME = {
    "Company Common Name": "Name",
    "TRBC Economic Sector Name": "Sector",
    "TRBC Business Sector Name": "BusinessSector",
    "TRBC Industry Name": "Industry",
    "ESG Score": "ESG",
    "ESG Combined Score": "ESG_Combined",
    "Environmental Pillar Score": "E_Score",
    "Social Pillar Score": "S_Score",
    "Governance Pillar Score": "G_Score",
    "Company Market Cap": "MktCap",
    "Country of Exchange": "Country",
}
meta = meta.rename(columns={c: COL_RENAME.get(c, c) for c in meta.columns})
for col in ["ESG", "ESG_Combined", "E_Score", "S_Score", "G_Score", "MktCap"]:
    if col in meta.columns:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")

meta.to_csv(f"{OUTPUT_DIR}russell1000_metadata.csv", index=False)
print(f"  → {len(meta)} rows")
print("  ✓ russell1000_metadata.csv")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: DAILY CLOSE PRICES (Russell 1000)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n[3/8] Downloading daily prices ({len(universe_rics)} stocks)...")
print("  ⏳ This takes 10-20 min.")

daily_prices, all_failed = robust_history(universe_rics, START_DATE, END_DATE)

print(f"\n  → {daily_prices.shape[0]} days × {daily_prices.shape[1]} stocks")
if all_failed:
    print(f"  ⚠ {len(all_failed)} instruments failed")
    pd.DataFrame({"RIC": all_failed}).to_csv(
        f"{OUTPUT_DIR}failed_price_downloads.csv", index=False
    )

daily_prices.to_csv(f"{OUTPUT_DIR}russell1000_daily_prices.csv")
print("  ✓ russell1000_daily_prices.csv")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4: HISTORICAL ESG SCORES
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n[4/8] Historical ESG scores ({ESG_YEARS[0]}–{ESG_YEARS[-1]})...")

ESG_FIELDS = [
    "TR.TRESGScore",
    "TR.TRESGCScore",
    "TR.EnvironmentPillarScore",
    "TR.SocialPillarScore",
    "TR.GovernancePillarScore",
]

esg_frames = []
for year in ESG_YEARS:
    print(f"  {year}...", end=" ", flush=True)
    params = {"SDate": f"{year}-01-01", "EDate": f"{year}-12-31", "Frq": "FY"}
    year_chunks = []
    for i in range(0, len(universe_rics), HIST_CHUNK):
        batch = universe_rics[i : i + HIST_CHUNK]
        try:
            chunk = ld.get_data(universe=batch, fields=ESG_FIELDS, parameters=params)
            if chunk is not None and not chunk.empty:
                chunk["Year"] = year
                year_chunks.append(chunk)
        except Exception:
            pass
        time.sleep(SLEEP_SEC)
    if year_chunks:
        ydf = pd.concat(year_chunks, ignore_index=True)
        esg_frames.append(ydf)
        print(f"OK ({len(ydf)} rows)")
    else:
        print("no data")

if esg_frames:
    esg_hist = pd.concat(esg_frames, ignore_index=True)
    esg_rename = {
        "ESG Score": "ESG", "ESG Combined Score": "ESG_Combined",
        "Environmental Pillar Score": "E_Score",
        "Social Pillar Score": "S_Score", "Governance Pillar Score": "G_Score",
    }
    esg_hist = esg_hist.rename(columns={c: esg_rename.get(c, c) for c in esg_hist.columns})
    for col in ["ESG", "ESG_Combined", "E_Score", "S_Score", "G_Score"]:
        if col in esg_hist.columns:
            esg_hist[col] = pd.to_numeric(esg_hist[col], errors="coerce")
    esg_hist.to_csv(f"{OUTPUT_DIR}russell1000_esg_historical.csv", index=False)
    print(f"  → {len(esg_hist)} total rows")
    print("  ✓ russell1000_esg_historical.csv")
else:
    print("  ⚠ No historical ESG data.")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: ALL FX RATES (EUR/USD, EUR/CHF, EUR/PLN)
# ═══════════════════════════════════════════════════════════════════════════
print("\n[5/8] FX rates (multi-currency)...")

fx_all = {}
for pair_name, ric_list in FX_PAIRS.items():
    print(f"  {pair_name}...", end=" ", flush=True)
    fx_df, used_ric = download_fx(pair_name, ric_list, START_DATE, END_DATE)
    if fx_df is not None:
        fx_df.to_csv(f"{OUTPUT_DIR}{pair_name.lower()}_daily_fx.csv")
        fx_all[pair_name] = fx_df
        print(f"OK ({len(fx_df)} rows, RIC: {used_ric})")
    else:
        print("FAILED")

# Also save a combined FX file for convenience
if fx_all:
    fx_combined = pd.DataFrame()
    for name, df in fx_all.items():
        col = "MID" if "MID" in df.columns else df.columns[0]
        fx_combined[name] = pd.to_numeric(df[col], errors="coerce")
    fx_combined.to_csv(f"{OUTPUT_DIR}fx_daily_all.csv")
    print(f"  ✓ fx_daily_all.csv ({len(fx_combined)} rows, {list(fx_all.keys())})")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 6: PORTFOLIO ETF PRICES
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n[6/8] Portfolio ETF prices ({len(PORTFOLIO_RICS)} RICs)...")

# Use 2025-01-01 as start — we only need data from before first trade (30.07.2025)
# but grab full year for context
PORTFOLIO_START = "2025-01-01"

port_prices, port_failed = robust_history(
    PORTFOLIO_RICS, PORTFOLIO_START, END_DATE, chunk=len(PORTFOLIO_RICS)
)

if not port_prices.empty:
    port_prices.to_csv(f"{OUTPUT_DIR}portfolio_etf_prices.csv")
    print(f"  → {port_prices.shape[0]} days × {port_prices.shape[1]} ETFs")
    print(f"  ✓ portfolio_etf_prices.csv")
    if port_failed:
        print(f"  ⚠ Failed: {port_failed}")
        print("    (SEMLEUR=INAV is an iNAV ticker — check SEML.L or EUNB.DE instead)")
else:
    print("  ⚠ Portfolio ETF download failed entirely")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 7: QUALITY OVERLAY (optional)
# ═══════════════════════════════════════════════════════════════════════════
print("\n[7/8] Quality & revision data...")

QUALITY_FIELDS = [
    "TR.F.PRETAXROEPCT",
    "TR.EpsPreSurprisePct",
    "TR.EPSActSurprise",
    "TR.F.DebtToEqPct",
    "TR.F.ReturnAvgTotEqPct",
    "TR.RevenueMean",
    "TR.EPSMean",
]

qual_chunks = []
for i in range(0, len(universe_rics), HIST_CHUNK):
    batch = universe_rics[i : i + HIST_CHUNK]
    try:
        chunk = ld.get_data(universe=batch, fields=QUALITY_FIELDS)
        if chunk is not None and not chunk.empty:
            qual_chunks.append(chunk)
    except Exception:
        pass
    time.sleep(SLEEP_SEC)

if qual_chunks:
    quality_df = pd.concat(qual_chunks, ignore_index=True)
    quality_df.to_csv(f"{OUTPUT_DIR}russell1000_quality_data.csv", index=False)
    print(f"  → {len(quality_df)} rows")
    print("  ✓ russell1000_quality_data.csv")
else:
    print("  ⚠ No quality data (non-critical)")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 8: BENCHMARK INDEX
# ═══════════════════════════════════════════════════════════════════════════
print("\n[8/8] Russell 1000 benchmark index...")

bench_saved = False
for ric in [".RUI", "0#.RUI"]:
    try:
        bench = ld.get_history(
            universe=ric, fields=["TRDPRC_1"],
            interval="daily", start=START_DATE, end=END_DATE,
        )
        if bench is not None and not bench.empty:
            bench.index = pd.to_datetime(bench.index)
            bench.to_csv(f"{OUTPUT_DIR}russell1000_index_prices.csv")
            print(f"  → {len(bench)} rows")
            print("  ✓ russell1000_index_prices.csv")
            bench_saved = True
            break
    except Exception as e:
        print(f"  ⚠ {ric}: {e}")

if not bench_saved:
    try:
        bench = ld.get_history(
            universe=".RUI", fields=["TR.PriceClose"],
            interval="daily", start=START_DATE, end=END_DATE,
        )
        if bench is not None and not bench.empty:
            bench.to_csv(f"{OUTPUT_DIR}russell1000_index_prices.csv")
            bench_saved = True
            print(f"  ✓ russell1000_index_prices.csv ({len(bench)} rows)")
    except Exception:
        pass
    if not bench_saved:
        print("  ⚠ Benchmark failed.")


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("DOWNLOAD COMPLETE")
print("=" * 70)

files = [
    ("russell1000_constituents.csv",     "R1000 universe"),
    ("russell1000_metadata.csv",         "Name, Sector, ESG, MktCap"),
    ("russell1000_daily_prices.csv",     "Daily close prices (~1000 stocks)"),
    ("russell1000_esg_historical.csv",   "Annual ESG 2014–present"),
    ("eurusd_daily_fx.csv",              "EUR/USD daily"),
    ("eurchf_daily_fx.csv",              "EUR/CHF daily"),
    ("eurpln_daily_fx.csv",              "EUR/PLN daily"),
    ("fx_daily_all.csv",                 "All FX combined"),
    ("portfolio_etf_prices.csv",         "Portfolio ETF daily prices"),
    ("russell1000_quality_data.csv",     "Quality overlay (optional)"),
    ("russell1000_index_prices.csv",     "Russell 1000 benchmark"),
]
for f, desc in files:
    print(f"  📄 {f:45s} {desc}")

print(f"""
┌──────────────────────────────────────────────────────────────────────┐
│  PORTFOLIO ETF NOTE                                                  │
│  Your broker shows SEMLEUR=INAV — that's an iNAV indicator.         │
│  Check if SEML.L or EUNB.DE matches your purchase price (~38.97).   │
│  If neither works, search in Workspace for the correct Xetra RIC.   │
│                                                                      │
│  FX PAIRS: EUR/USD, EUR/CHF, EUR/PLN — all for EUR conversion       │
│                                                                      │
│  Copy all CSVs → run backtest_offline.py                             │
└──────────────────────────────────────────────────────────────────────┘
""")

ld.close_session()
print("Session closed.")
