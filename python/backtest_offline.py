"""
===============================================================================
OFFLINE BACKTEST — ESG + Risk-Managed Momentum vs Personal Portfolio
===============================================================================
Runs entirely on CSVs from lseg_data_download.py. No API needed.

Part A: Momentum strategy backtest (2015–present) — all returns in EUR
Part B: Personal portfolio replay (Jul 2025–present) — EUR-denominated
Part C: Comparison dashboard

All returns are EUR-denominated (FX-adjusted).

Author: Farkas Tallos | WU Vienna
===============================================================================
"""

import numpy as np
import pandas as pd
from datetime import date
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ─────────────────────────────────────────────────────────────────
DATA_DIR = ""  # adjust if CSVs are in a subfolder

# Strategy params (matching competition notebook)
LOOKBACK_W         = 26
SKIP_W             = 1
REB_W              = 2
TOP_N              = 15
MAX_W_PER_NAME     = 0.10
ESG_MIN            = 50
ESG_TILT_STRENGTH  = 0.25
RV_SHORT_W         = 6
RV_LONG_W          = 26
WEEKLY_FFILL_LIMIT = 2
MIN_RECENT_COV     = 0.80

# Cost model (Lightyear)
INITIAL_AUM_EUR    = 10_000.0
BROKER_BPS         = 0.0010
BROKER_MIN_USD     = 0.10
BROKER_MAX_USD     = 1.00

# Backtest window
BT_START = "2015-01-01"
BT_END   = date.today().isoformat()

# ─── PERSONAL PORTFOLIO TRADES ──────────────────────────────────────────────
# Parsed from your Lightyear trade history (settled trades only)
# Format: (date, action, RIC, qty, price, currency)
PORTFOLIO_TRADES = [
    ("2025-07-30", "BUY",  "IXG.N",         184,  112.232283, "USD"),
    ("2025-07-30", "BUY",  "IXP.N",         183,  111.865000, "USD"),
    ("2025-07-30", "BUY",  "EUNH.DE",       197,  110.284500, "EUR"),
    ("2025-07-30", "BUY",  "CEMR.DE",      1081,   13.386000, "EUR"),
    ("2025-08-18", "BUY",  "VFEM.DE",       820,   60.700000, "EUR"),
    ("2025-08-18", "BUY",  "SWICHA.S",      495,   21.205000, "CHF"),
    ("2025-08-18", "BUY",  "SEML.L",        627,   38.973400, "EUR"),  # iNAV→actual RIC
    ("2025-08-19", "BUY",  "ETFBW20TR.WA", 1195,   58.980000, "PLN"),
    ("2025-10-27", "SELL", "IXG.N",         184,  115.510000, "USD"),
    ("2025-10-27", "BUY",  "IXN.N",         193,  110.160000, "USD"),
    ("2025-11-03", "BUY",  "UBUD.DE",       400,   37.695000, "EUR"),
]
# SEML.L note: your broker shows SEMLEUR=INAV. If SEML.L doesn't match,
# change to EUNB.DE or whatever RIC resolved in the downloader.

# Currency → FX file mapping
# FX files contain rates quoted as "X per 1 EUR" (EURUSD, EURCHF, EURPLN)
CURRENCY_FX_FILE = {
    "USD": "eurusd_daily_fx.csv",
    "CHF": "eurchf_daily_fx.csv",
    "PLN": "eurpln_daily_fx.csv",
    "EUR": None,  # no conversion needed
}

print("=" * 70)
print("ESG + RISK-MANAGED MOMENTUM vs PERSONAL PORTFOLIO")
print(f"Momentum period: {BT_START} → {BT_END}")
print(f"Portfolio period: 2025-07-30 → {BT_END}")
print("Base currency: EUR")
print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════
print("\n[1] Loading CSVs...")

# --- Russell 1000 daily prices (USD) ---
daily_prices = pd.read_csv(
    f"{DATA_DIR}russell1000_daily_prices.csv", index_col=0, parse_dates=True
)
daily_prices = daily_prices.apply(pd.to_numeric, errors="coerce")
print(f"  R1000 prices: {daily_prices.shape[0]} days × {daily_prices.shape[1]} stocks")

# --- Metadata ---
meta = pd.read_csv(f"{DATA_DIR}russell1000_metadata.csv")
meta["ESG"] = pd.to_numeric(meta.get("ESG"), errors="coerce")
meta["MktCap"] = pd.to_numeric(meta.get("MktCap"), errors="coerce")
print(f"  Metadata: {len(meta)} rows")

# --- Historical ESG ---
try:
    esg_hist = pd.read_csv(f"{DATA_DIR}russell1000_esg_historical.csv")
    for col in ["ESG", "ESG_Combined", "E_Score", "S_Score", "G_Score"]:
        if col in esg_hist.columns:
            esg_hist[col] = pd.to_numeric(esg_hist[col], errors="coerce")
    print(f"  Historical ESG: {len(esg_hist)} rows")
    USE_HIST_ESG = True
except FileNotFoundError:
    print("  Historical ESG: not found → using current snapshot")
    USE_HIST_ESG = False

# --- FX rates ---
# Load EUR/USD (for momentum strategy — R1000 stocks are USD-priced)
def load_fx(filename, fallback_val=1.0):
    """Load FX daily series. Returns rate as 'foreign per 1 EUR'."""
    try:
        fx_raw = pd.read_csv(f"{DATA_DIR}{filename}", index_col=0, parse_dates=True)
        for col in ["MID", "TRDPRC_1"]:
            if col in fx_raw.columns:
                s = pd.to_numeric(fx_raw[col], errors="coerce").dropna()
                if len(s) > 0:
                    return s
        # Fallback: first numeric column
        s = pd.to_numeric(fx_raw.iloc[:, 0], errors="coerce").dropna()
        return s if len(s) > 0 else None
    except FileNotFoundError:
        return None


# EUR/USD: how many USD per 1 EUR (e.g. ~1.08)
fx_eurusd = load_fx("eurusd_daily_fx.csv")
if fx_eurusd is not None:
    print(f"  FX EUR/USD: {len(fx_eurusd)} days (latest: {fx_eurusd.iloc[-1]:.4f})")
else:
    print("  FX EUR/USD: not found → using 1.08")
    fx_eurusd = pd.Series(1.08, index=daily_prices.index)

# EUR/CHF
fx_eurchf = load_fx("eurchf_daily_fx.csv")
if fx_eurchf is not None:
    print(f"  FX EUR/CHF: {len(fx_eurchf)} days (latest: {fx_eurchf.iloc[-1]:.4f})")
else:
    print("  FX EUR/CHF: not found → using 0.94")
    fx_eurchf = pd.Series(0.94, index=daily_prices.index)

# EUR/PLN
fx_eurpln = load_fx("eurpln_daily_fx.csv")
if fx_eurpln is not None:
    print(f"  FX EUR/PLN: {len(fx_eurpln)} days (latest: {fx_eurpln.iloc[-1]:.4f})")
else:
    print("  FX EUR/PLN: not found → using 4.28")
    fx_eurpln = pd.Series(4.28, index=daily_prices.index)

# --- Combined FX fallback: try fx_daily_all.csv ---
try:
    fx_all_df = pd.read_csv(f"{DATA_DIR}fx_daily_all.csv", index_col=0, parse_dates=True)
    for pair, series_name in [("EURUSD", "fx_eurusd"), ("EURCHF", "fx_eurchf"), ("EURPLN", "fx_eurpln")]:
        if pair in fx_all_df.columns:
            s = pd.to_numeric(fx_all_df[pair], errors="coerce").dropna()
            if len(s) > 0 and locals()[series_name] is None:
                locals()[series_name] = s
                print(f"  FX {pair}: loaded from fx_daily_all.csv")
except FileNotFoundError:
    pass

# --- Benchmark ---
try:
    bench_raw = pd.read_csv(
        f"{DATA_DIR}russell1000_index_prices.csv", index_col=0, parse_dates=True
    )
    bench_daily = pd.to_numeric(
        bench_raw.iloc[:, 0] if bench_raw.shape[1] == 1 else bench_raw["TRDPRC_1"],
        errors="coerce",
    ).dropna()
    print(f"  Benchmark: {len(bench_daily)} daily index levels")
except FileNotFoundError:
    bench_daily = None
    print("  Benchmark: not found")

# --- Portfolio ETF prices ---
try:
    port_etf_prices = pd.read_csv(
        f"{DATA_DIR}portfolio_etf_prices.csv", index_col=0, parse_dates=True
    )
    port_etf_prices = port_etf_prices.apply(pd.to_numeric, errors="coerce")
    print(f"  Portfolio ETFs: {port_etf_prices.shape[0]} days × {port_etf_prices.shape[1]} ETFs")
except FileNotFoundError:
    port_etf_prices = None
    print("  Portfolio ETFs: not found (will skip portfolio comparison)")

# Quality (optional)
try:
    quality = pd.read_csv(f"{DATA_DIR}russell1000_quality_data.csv")
    print(f"  Quality: {len(quality)} rows")
except FileNotFoundError:
    quality = None
    print("  Quality: not found (non-critical)")


# ═══════════════════════════════════════════════════════════════════════════
# PREPARE DATA (Momentum)
# ═══════════════════════════════════════════════════════════════════════════
print("\n[2] Preparing weekly data...")

warmup_start = pd.Timestamp(BT_START) - pd.DateOffset(months=8)
daily_prices = daily_prices.loc[warmup_start:]

# Resample to weekly W-FRI
weekly = daily_prices.resample("W-FRI").last().ffill(limit=WEEKLY_FFILL_LIMIT)

# Coverage filter
cov_window = min(LOOKBACK_W + RV_LONG_W + 8, weekly.shape[0])
recent = weekly.iloc[-cov_window:]
keep = recent.notna().mean()
weekly = weekly[keep[keep >= MIN_RECENT_COV].index]

weekly = weekly.apply(pd.to_numeric, errors="coerce")

# ── EUR CONVERSION for Russell 1000 returns ──
# R1000 stocks are USD-priced. Convert to EUR: P_eur = P_usd / EURUSD
fx_eurusd_weekly = fx_eurusd.resample("W-FRI").last().ffill()
# Align FX to weekly price index
fx_aligned = fx_eurusd_weekly.reindex(weekly.index).ffill().bfill()
# Price in EUR = Price in USD / (USD per EUR)
weekly_eur = weekly.div(fx_aligned, axis=0)

# Returns in EUR terms
rets_eur = weekly_eur.pct_change().replace([np.inf, -np.inf], np.nan)

# Also keep USD returns for reference
rets_usd = weekly.pct_change().replace([np.inf, -np.inf], np.nan)

# FX return component
fx_ret = fx_aligned.pct_change()  # positive = EUR weakening (good for USD holder)

print(f"  Weekly matrix: {weekly.shape[0]} weeks × {weekly.shape[1]} stocks")
print(f"  EUR conversion applied (EUR/USD FX)")


# ═══════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def get_esg_series_for_date(dt, instruments):
    if USE_HIST_ESG:
        year = dt.year
        mask = esg_hist["Year"] <= year
        sub = esg_hist.loc[mask].sort_values("Year", ascending=False)
        sub = sub.drop_duplicates(subset=["Instrument"], keep="first")
        esg_map = sub.set_index("Instrument")["ESG"]
        return esg_map.reindex(instruments)
    else:
        esg_map = meta.drop_duplicates("Instrument").set_index("Instrument")["ESG"]
        return esg_map.reindex(instruments)


def sector_zscore(values, sectors):
    df = pd.DataFrame({"x": values, "sec": sectors})
    mu = df.groupby("sec")["x"].transform("mean")
    sd = df.groupby("sec")["x"].transform("std").replace(0, np.nan)
    z = (df["x"] - mu) / sd
    return z.fillna(0.0)


def sector_neutralize(mult, sectors):
    s = pd.Series(mult).copy()
    sec = pd.Series(sectors).reindex(s.index)
    sec_avg = s.groupby(sec).transform("mean").replace(0, np.nan)
    return (s / sec_avg).fillna(1.0)


def renorm_cap(w, cap=MAX_W_PER_NAME):
    w = w.clip(lower=0)
    if w.sum() <= 0:
        return w
    w = w / w.sum()
    for _ in range(10):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        rest = ~over
        rest_sum = w[rest].sum()
        if rest_sum <= 0:
            break
        w[rest] += excess * (w[rest] / rest_sum)
    return w / w.sum() if w.sum() > 0 else w


def ann_stats(x, freq=52):
    x = x.dropna()
    if len(x) < 4:
        return dict(AnnRet=np.nan, AnnVol=np.nan, Sharpe=np.nan,
                    CumRet=np.nan, MaxDD=np.nan, HitRate=np.nan,
                    Sortino=np.nan, Calmar=np.nan)
    mu = x.mean() * freq
    sig = x.std() * np.sqrt(freq)
    sh = mu / sig if sig > 0 else np.nan
    curve = (1 + x).cumprod()
    cum = curve.iloc[-1] - 1
    dd = (curve / curve.cummax() - 1).min()
    hit = (x > 0).mean()
    downside = x[x < 0].std() * np.sqrt(freq)
    sortino = mu / downside if downside > 0 else np.nan
    calmar = mu / abs(dd) if dd < 0 else np.nan
    return dict(AnnRet=mu, AnnVol=sig, Sharpe=sh, CumRet=cum,
                MaxDD=dd, HitRate=hit, Sortino=sortino, Calmar=calmar)


# ═══════════════════════════════════════════════════════════════════════════
# MOMENTUM SIGNAL
# ═══════════════════════════════════════════════════════════════════════════
print("\n[3] Computing momentum signals...")

# Momentum computed on USD prices (cross-sectional ranking doesn't change with FX)
px = weekly.apply(pd.to_numeric, errors="coerce")
mom_raw = px / px.shift(LOOKBACK_W + SKIP_W) - 1.0
mom = mom_raw.shift(SKIP_W).dropna(how="all")

idx = weekly.index.intersection(mom.index).intersection(rets_eur.index)
weekly = weekly.reindex(idx)
weekly_eur = weekly_eur.reindex(idx)
rets_eur = rets_eur.reindex(idx)
rets_usd = rets_usd.reindex(idx)
mom = mom.reindex(idx)

print(f"  Momentum signal: {mom.shape[0]} weeks × {mom.shape[1]} stocks")


# ═══════════════════════════════════════════════════════════════════════════
# VOLATILITY SCALING
# ═══════════════════════════════════════════════════════════════════════════
print("\n[4] Computing volatility scaling factors...")

# Vol scaling on EUR returns (investor's realized vol)
rv_short = rets_eur.rolling(RV_SHORT_W).std() * np.sqrt(52)
rv_long = rets_eur.rolling(RV_LONG_W).std() * np.sqrt(52)
sf = (rv_short / rv_long).replace([np.inf, -np.inf], np.nan).fillna(1.0)

print(f"  Vol scaling matrix: {sf.shape}")


# ═══════════════════════════════════════════════════════════════════════════
# BUILD PORTFOLIO WEIGHTS (Momentum Strategy)
# ═══════════════════════════════════════════════════════════════════════════
print("\n[5] Constructing momentum portfolio weights...")

sec_map = meta.drop_duplicates("Instrument").set_index("Instrument")
sec_all = sec_map["Sector"].astype(str) if "Sector" in sec_map.columns else pd.Series("Unknown", index=sec_map.index)


def build_strategy(name, use_esg_tilt=False, use_vol_scale=False):
    instruments = mom.columns.tolist()
    w_sched = pd.DataFrame(0.0, index=mom.index, columns=instruments)

    for dt in w_sched.index[::REB_W]:
        esg_scores = get_esg_series_for_date(dt, instruments)
        eligible_mask = esg_scores >= ESG_MIN
        eligible_names = esg_scores[eligible_mask].index.tolist()

        sc = mom.loc[dt].reindex(eligible_names).dropna().sort_values(ascending=False)
        if sc.empty:
            continue
        choose = sc.index[:TOP_N]

        w = pd.Series(1.0 / len(choose), index=choose).clip(upper=MAX_W_PER_NAME)
        w = w / w.sum()

        if use_esg_tilt:
            esg_held = esg_scores.reindex(choose).fillna(50)
            sec_held = sec_all.reindex(choose).fillna("Unknown")
            esg_z = sector_zscore(esg_held, sec_held)
            raw_tilt = 1.0 + ESG_TILT_STRENGTH * esg_z
            mult = sector_neutralize(raw_tilt, sec_held)
            w = (w * mult).fillna(0.0)
            w = renorm_cap(w, MAX_W_PER_NAME)

        w_sched.loc[dt, w.index] = w.values

    w_sched = w_sched.replace(0, np.nan).ffill().fillna(0.0)
    w_trade = w_sched.shift(1).fillna(0.0)
    rs = w_trade.sum(axis=1)
    nz = rs > 0
    w_trade.loc[nz] = w_trade.loc[nz].div(rs.loc[nz], axis=0)

    if use_vol_scale:
        w_scaled = (w_trade * sf.reindex_like(w_trade)).fillna(0.0)
        row_sums = w_scaled.sum(axis=1)
        nz2 = row_sums > 0
        w_scaled.loc[nz2] = w_scaled.loc[nz2].div(row_sums.loc[nz2], axis=0)
        w_trade = w_scaled

    # ── EUR returns: use rets_eur (already FX-adjusted) ──
    port_rets = (w_trade * rets_eur).sum(axis=1).clip(-0.60, 0.60)
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()
    port_rets = port_rets.loc[BT_START:]
    w_trade = w_trade.reindex(port_rets.index)

    return w_trade, port_rets


# ═══════════════════════════════════════════════════════════════════════════
# RUN STRATEGY VARIANTS
# ═══════════════════════════════════════════════════════════════════════════
print("\n[6] Running strategy variants (EUR returns)...")

variants = {
    "PureMomentum":              (False, False),
    "Momentum_VolScale":         (False, True),
    "Momentum_ESGTilt":          (True,  False),
    "Momentum_ESGTilt_VolScale": (True,  True),
}

results = {}
for vname, (esg, vol) in variants.items():
    print(f"  {vname}...", end=" ")
    w, r = build_strategy(vname, use_esg_tilt=esg, use_vol_scale=vol)
    stats = ann_stats(r)
    results[vname] = {"weights": w, "returns": r, "stats": stats}
    print(f"Sharpe={stats['Sharpe']:.3f}, CumRet={stats['CumRet']:.1%}, MaxDD={stats['MaxDD']:.1%}")

# Benchmark (EUR-adjusted)
if bench_daily is not None:
    bench_weekly = bench_daily.resample("W-FRI").last().ffill()
    # R1000 is USD → convert to EUR
    fx_for_bench = fx_eurusd_weekly.reindex(bench_weekly.index).ffill().bfill()
    bench_eur = bench_weekly / fx_for_bench
    bench_rets_eur = bench_eur.pct_change().dropna().loc[BT_START:]
    bench_stats = ann_stats(bench_rets_eur)
    print(f"  Benchmark (EUR): Sharpe={bench_stats['Sharpe']:.3f}, CumRet={bench_stats['CumRet']:.1%}")


# ═══════════════════════════════════════════════════════════════════════════
# PART B: PERSONAL PORTFOLIO REPLAY
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[7] PERSONAL PORTFOLIO REPLAY (EUR)")
print("=" * 70)

portfolio_rets_eur = None

if port_etf_prices is not None:
    # Build FX lookup: given a currency, return daily series of "currency per 1 EUR"
    fx_lookup = {
        "USD": fx_eurusd,
        "CHF": fx_eurchf,
        "PLN": fx_eurpln,
    }

    # ── Determine currency for each RIC ──
    ric_currency = {}
    for _, action, ric, qty, price, ccy in PORTFOLIO_TRADES:
        ric_currency[ric] = ccy

    # ── Convert all ETF prices to EUR ──
    etf_eur = pd.DataFrame(index=port_etf_prices.index)

    for ric in port_etf_prices.columns:
        ccy = ric_currency.get(ric, "EUR")
        local_price = port_etf_prices[ric]

        if ccy == "EUR":
            etf_eur[ric] = local_price
        elif ccy in fx_lookup and fx_lookup[ccy] is not None:
            # fx rate = foreign per 1 EUR → EUR price = local price / fx rate
            fx_rate = fx_lookup[ccy].reindex(local_price.index).ffill().bfill()
            etf_eur[ric] = local_price / fx_rate
        else:
            print(f"  ⚠ No FX for {ric} ({ccy}), assuming 1:1")
            etf_eur[ric] = local_price

    # ── Parse trades into a position timeline ──
    # Track shares held per RIC over time
    trades_df = pd.DataFrame(
        PORTFOLIO_TRADES,
        columns=["Date", "Action", "RIC", "Qty", "Price", "Currency"]
    )
    trades_df["Date"] = pd.to_datetime(trades_df["Date"])
    trades_df = trades_df.sort_values("Date")

    # Build daily position schedule
    all_dates = etf_eur.index.sort_values()
    all_rics = sorted(set(trades_df["RIC"].unique()) & set(etf_eur.columns))
    missing_rics = set(trades_df["RIC"].unique()) - set(etf_eur.columns)

    if missing_rics:
        print(f"\n  ⚠ Missing price data for: {missing_rics}")
        print("    These positions will be excluded from the replay.")
        print("    Fix: check if SEML.L should be EUNB.DE or another RIC.\n")

    positions = pd.DataFrame(0.0, index=all_dates, columns=all_rics)

    # Apply trades chronologically
    current_shares = {ric: 0 for ric in all_rics}
    trade_costs_eur = []

    for _, row in trades_df.iterrows():
        ric = row["RIC"]
        if ric not in all_rics:
            continue

        if row["Action"] == "BUY":
            current_shares[ric] += row["Qty"]
        elif row["Action"] == "SELL":
            current_shares[ric] -= row["Qty"]

        # Cost: convert trade value to EUR
        trade_val_local = row["Qty"] * row["Price"]
        ccy = row["Currency"]
        if ccy == "EUR":
            trade_val_eur = trade_val_local
        elif ccy in fx_lookup and fx_lookup[ccy] is not None:
            fx_at_trade = fx_lookup[ccy].asof(row["Date"])
            trade_val_eur = trade_val_local / fx_at_trade if pd.notna(fx_at_trade) else trade_val_local
        else:
            trade_val_eur = trade_val_local

        cost_eur = max(trade_val_eur * BROKER_BPS, 0.10)  # min ~0.10 EUR
        trade_costs_eur.append(cost_eur)

        # Set position from trade date onward
        mask = positions.index >= row["Date"]
        for r in all_rics:
            positions.loc[mask, r] = current_shares[r]

    total_costs_eur = sum(trade_costs_eur)

    # ── Compute daily portfolio value in EUR ──
    portfolio_value = (positions * etf_eur[all_rics]).sum(axis=1)
    portfolio_value = portfolio_value[portfolio_value > 0]

    if len(portfolio_value) > 5:
        # Weekly resample for comparison
        port_weekly = portfolio_value.resample("W-FRI").last().ffill()
        portfolio_rets_eur = port_weekly.pct_change().dropna()

        # Stats
        port_stats = ann_stats(portfolio_rets_eur)

        # Calculate total invested (sum of all buy costs in EUR)
        total_invested = 0
        for _, row in trades_df[trades_df["Action"] == "BUY"].iterrows():
            val_local = row["Qty"] * row["Price"]
            ccy = row["Currency"]
            if ccy == "EUR":
                total_invested += val_local
            elif ccy in fx_lookup and fx_lookup[ccy] is not None:
                fx_at = fx_lookup[ccy].asof(row["Date"])
                total_invested += val_local / fx_at if pd.notna(fx_at) else val_local
            else:
                total_invested += val_local

        # Add back proceeds from sales
        total_sold = 0
        for _, row in trades_df[trades_df["Action"] == "SELL"].iterrows():
            val_local = row["Qty"] * row["Price"]
            ccy = row["Currency"]
            if ccy == "EUR":
                total_sold += val_local
            elif ccy in fx_lookup and fx_lookup[ccy] is not None:
                fx_at = fx_lookup[ccy].asof(row["Date"])
                total_sold += val_local / fx_at if pd.notna(fx_at) else val_local
            else:
                total_sold += val_local

        current_value = portfolio_value.iloc[-1]
        net_invested = total_invested - total_sold  # cash still in market
        pnl_eur = current_value - net_invested
        pnl_pct = pnl_eur / net_invested * 100 if net_invested > 0 else 0

        print(f"\n  Portfolio summary (EUR):")
        print(f"    Total invested:  €{total_invested:>12,.2f}")
        print(f"    Total sold:      €{total_sold:>12,.2f}")
        print(f"    Net in market:   €{net_invested:>12,.2f}")
        print(f"    Current value:   €{current_value:>12,.2f}")
        print(f"    P&L (EUR):       €{pnl_eur:>12,.2f} ({pnl_pct:+.2f}%)")
        print(f"    Trading costs:   €{total_costs_eur:>12,.2f}")
        print(f"    Ann.Return:      {port_stats['AnnRet']:.2%}")
        print(f"    Ann.Vol:         {port_stats['AnnVol']:.2%}")
        print(f"    Sharpe:          {port_stats['Sharpe']:.3f}")
        print(f"    MaxDD:           {port_stats['MaxDD']:.2%}")

        # Position breakdown
        print(f"\n  Current positions:")
        last_pos = positions.iloc[-1]
        last_prices = etf_eur[all_rics].iloc[-1]
        for ric in all_rics:
            shares = last_pos[ric]
            if shares > 0:
                val = shares * last_prices.get(ric, 0)
                wgt = val / current_value * 100 if current_value > 0 else 0
                ccy = ric_currency.get(ric, "EUR")
                print(f"    {ric:20s} {int(shares):>6} shares  €{val:>10,.2f}  ({wgt:5.1f}%)  [{ccy}]")
    else:
        print("  ⚠ Not enough portfolio data for analysis")


# ═══════════════════════════════════════════════════════════════════════════
# LEADERBOARD (all EUR)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STRATEGY LEADERBOARD (ALL EUR-DENOMINATED)")
print("=" * 70)

rows = []
for vname, res in results.items():
    s = res["stats"]
    rows.append({
        "Strategy": vname,
        "Ann.Return": f"{s['AnnRet']:.2%}",
        "Ann.Vol": f"{s['AnnVol']:.2%}",
        "Sharpe": f"{s['Sharpe']:.3f}",
        "Sortino": f"{s['Sortino']:.3f}" if pd.notna(s['Sortino']) else "N/A",
        "MaxDD": f"{s['MaxDD']:.2%}",
        "CumReturn": f"{s['CumRet']:.2%}",
        "HitRate": f"{s['HitRate']:.1%}",
    })

if bench_daily is not None:
    rows.append({
        "Strategy": "Russell1000 (EUR)",
        "Ann.Return": f"{bench_stats['AnnRet']:.2%}",
        "Ann.Vol": f"{bench_stats['AnnVol']:.2%}",
        "Sharpe": f"{bench_stats['Sharpe']:.3f}",
        "Sortino": f"{bench_stats['Sortino']:.3f}" if pd.notna(bench_stats.get('Sortino')) else "N/A",
        "MaxDD": f"{bench_stats['MaxDD']:.2%}",
        "CumReturn": f"{bench_stats['CumRet']:.2%}",
        "HitRate": f"{bench_stats['HitRate']:.1%}",
    })

if portfolio_rets_eur is not None:
    ps = port_stats
    rows.append({
        "Strategy": "★ Personal Portfolio (EUR)",
        "Ann.Return": f"{ps['AnnRet']:.2%}",
        "Ann.Vol": f"{ps['AnnVol']:.2%}",
        "Sharpe": f"{ps['Sharpe']:.3f}",
        "Sortino": f"{ps['Sortino']:.3f}" if pd.notna(ps['Sortino']) else "N/A",
        "MaxDD": f"{ps['MaxDD']:.2%}",
        "CumReturn": f"{ps['CumRet']:.2%}",
        "HitRate": f"{ps['HitRate']:.1%}",
    })

leaderboard = pd.DataFrame(rows)
print(leaderboard.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════
# OVERLAP COMPARISON (momentum vs portfolio, same period)
# ═══════════════════════════════════════════════════════════════════════════
if portfolio_rets_eur is not None and len(portfolio_rets_eur) > 4:
    print("\n" + "=" * 70)
    print("HEAD-TO-HEAD: MOMENTUM vs PORTFOLIO (same period)")
    print("=" * 70)

    # Trim momentum to portfolio period
    port_start = portfolio_rets_eur.index[0]
    port_end = portfolio_rets_eur.index[-1]

    compare = {}
    for vname, res in results.items():
        trimmed = res["returns"].loc[port_start:port_end]
        if len(trimmed) > 4:
            compare[vname] = ann_stats(trimmed)

    if bench_daily is not None:
        trimmed_bench = bench_rets_eur.loc[port_start:port_end]
        if len(trimmed_bench) > 4:
            compare["Russell1000 (EUR)"] = ann_stats(trimmed_bench)

    compare["★ Personal Portfolio"] = port_stats

    print(f"\n  Period: {port_start.strftime('%Y-%m-%d')} → {port_end.strftime('%Y-%m-%d')}")
    print(f"  ({len(portfolio_rets_eur)} weeks)\n")

    comp_rows = []
    for name, s in compare.items():
        comp_rows.append({
            "Strategy": name,
            "Return": f"{s['AnnRet']:.2%}",
            "Vol": f"{s['AnnVol']:.2%}",
            "Sharpe": f"{s['Sharpe']:.3f}",
            "MaxDD": f"{s['MaxDD']:.2%}",
            "CumRet": f"{s['CumRet']:.2%}",
        })
    comp_df = pd.DataFrame(comp_rows)
    print(comp_df.to_string(index=False))
    comp_df.to_csv(f"{DATA_DIR}head_to_head_comparison.csv", index=False)
    print(f"\n  ✓ head_to_head_comparison.csv")


# ═══════════════════════════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════════════════════════
print("\n\nExporting results...")

best_name = "Momentum_ESGTilt_VolScale"
best = results[best_name]

# Weekly returns (all EUR)
all_returns = pd.DataFrame({
    vname: res["returns"] for vname, res in results.items()
})
if bench_daily is not None:
    all_returns["Benchmark_EUR"] = bench_rets_eur.reindex(all_returns.index)
if portfolio_rets_eur is not None:
    all_returns["PersonalPortfolio_EUR"] = portfolio_rets_eur.reindex(all_returns.index)
all_returns.to_csv(f"{DATA_DIR}backtest_weekly_returns_eur.csv")

# Cumulative
cum_rets = (1 + all_returns).cumprod()
cum_rets.to_csv(f"{DATA_DIR}backtest_cumulative_returns_eur.csv")

# Current holdings
last_w = best["weights"].iloc[-1]
live = last_w[last_w > 0].sort_values(ascending=False).head(TOP_N)
if live.sum() > 0:
    live = live / live.sum()

holdings = pd.DataFrame({
    "RIC": live.index,
    "Weight": live.values,
    "Name": [sec_map.loc[r, "Name"] if r in sec_map.index and "Name" in sec_map.columns else "" for r in live.index],
    "Sector": [sec_all.get(r, "Unknown") for r in live.index],
})
holdings.to_csv(f"{DATA_DIR}backtest_current_holdings.csv", index=False)

# Leaderboard
leaderboard.to_csv(f"{DATA_DIR}backtest_leaderboard.csv", index=False)

# Portfolio daily value
if portfolio_rets_eur is not None:
    portfolio_value.to_csv(f"{DATA_DIR}portfolio_daily_value_eur.csv")

print("  ✓ backtest_weekly_returns_eur.csv")
print("  ✓ backtest_cumulative_returns_eur.csv")
print("  ✓ backtest_current_holdings.csv")
print("  ✓ backtest_leaderboard.csv")
if portfolio_rets_eur is not None:
    print("  ✓ portfolio_daily_value_eur.csv")
    print("  ✓ head_to_head_comparison.csv")

print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║  ALL RETURNS ARE EUR-DENOMINATED                                     ║
║                                                                      ║
║  Momentum strategy: USD prices ÷ EUR/USD FX → EUR returns            ║
║  Portfolio ETFs:    Each converted via its native FX pair             ║
║    EUR-listed (Xetra): no conversion                                 ║
║    USD-listed (NYSE):  ÷ EUR/USD                                     ║
║    CHF-listed (SIX):   ÷ EUR/CHF                                     ║
║    PLN-listed (WSE):   ÷ EUR/PLN                                     ║
║                                                                      ║
║  Best momentum: {best_name:50s}  ║
║  Sharpe: {best['stats']['Sharpe']:6.3f}  |  Cum.Return: {best['stats']['CumRet']:8.2%} (EUR)           ║
╚══════════════════════════════════════════════════════════════════════╝
""")
