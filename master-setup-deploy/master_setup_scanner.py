"""
==============================================================================
  MASTER SETUP SCANNER  (Momentum Base Breakout with Shakeout)
  for NSE-listed stocks (dynamic universe)
==============================================================================

Codifies the "MASTER IN ONE SETUP" strategy: a momentum leader that builds a
base, gets shaken out below its key EMAs, reclaims them on volume, coils into a
tight range above stacked EMAs, and then breaks out on a volume surge.

Unlike a shape-fitting scanner (e.g. cup & handle), this validates a SEQUENCE
of phases IN ORDER. Each stock's timeline must pass through all six stages; the
detector returns None the moment any stage fails.

THE SIX STAGES:

  1. STRONG UPMOVE (Stage-2 uptrend + prior leg)
       - Close > EMA50 > EMA200, and EMA200 rising
       - Within 25% of the 52-week high, >= 25% above the 52-week low
       - A prior impulse leg of >= --min-prior-leg % somewhere in the lookback

  2. BREAKOUT ATTEMPTS (base building)
       - After the leg, price forms a base and tests a resistance repeatedly.
       - Counted as bars trading within --attempt-band % of the pivot high.
         Reported as 'attempts'; gated only if --min-attempts > 0.

  3. BELOW KEY EMA & RECOVERY (the shakeout — the signature of this setup)
       - A recent bar closes BELOW EMA50 (undercut / weak-hands shakeout)
       - that is later RECLAIMED (close back above EMA50).

  4. BUYING INTEREST RETURNS (volume-confirmed reclaim)  [MODERATE, default]
       - The reclaim candle is bullish (close > open) AND trades above the
         50-day average volume. This is what separates a real shakeout-reclaim
         from a limp drift back over the line.

  5. TIGHT RANGE CONSOLIDATION (ATR-relative)
       - EMA20 > EMA50 (stacked) and price above both
       - Range of the last --tight-window bars, measured in ATRs, is
         <= --max-range-atr  (adapts to each stock's own volatility)
       - Volume dry-up: last-10-bar avg volume < 50-bar avg volume
       - ATR contracting: current ATR < ATR at the start of the window

  6. CLEAN BUY POINT
       - pivot = highest high of the tight-range window
       - COILED    : price within --proximity % below the pivot (watchlist)
       - TRIGGERED : today closes above the pivot on volume >= --vol-mult x
                     the 50-day average volume (actionable breakout)

OUTPUT (one row per match):
  symbol, state, score, price, pivot, dist_to_pivot %, base range (% and ATR),
  prior_leg %, attempts, pct_below_52wh, volume/ATR flags, and the dates of the
  shakeout low, reclaim bar, and base start.

USAGE:
  pip install yfinance pandas numpy tqdm requests
  python master_setup_scanner.py
  python master_setup_scanner.py --mode triggered --universe nifty500
  python send_results.py --csv master_setup_results.csv --to you@example.com

OPTIONAL FLAGS:
  --mode            both   both | coiled | triggered                (default both)
  --universe        all    all | nifty500 | nifty200 | nifty100     (default all)
  --years           2      Lookback period in years                 (default 2)
  --min-prior-leg   30     Min prior impulse leg %                   (default 30)
  --shakeout-lookback 70   Bars to search for the shakeout          (default 70)
  --tight-window    12     Bars in the consolidation window         (default 12)
  --max-range-atr   5.0    Max base range in ATRs (tightness)       (default 5.0)
  --proximity       6.0    Max % below pivot to be COILED           (default 6.0)
  --vol-mult        1.5    Breakout volume multiple for TRIGGERED   (default 1.5)
  --attempt-band    4.0    % band around pivot counted as attempts  (default 4.0)
  --min-attempts    0      Require >= N breakout attempts (0 = off)  (default 0)
  --min-score       0      Only report candidates scoring >= N       (default 0)
  --workers         16     Concurrent download threads              (default 16)
  --output   master_setup_results.csv   Output CSV
  --symbols  ABC,XYZ       Skip universe fetch; scan a manual list
  --verbose                Print per-symbol skip reasons
==============================================================================
"""

import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm

warnings.filterwarnings("ignore")


# =============================================================================
# OUTPUT HELPER: append date-stamped results to a single cumulative file
# =============================================================================
def append_with_date(df, output_path):
    """
    Append the results DataFrame to output_path with a leading 'scan_date'
    column. Writes the header only if the file does not yet exist, so repeated
    runs accumulate one growing history file. Returns rows appended.
    """
    import os
    from datetime import datetime as _dt
    out = df.copy()
    out.insert(0, "scan_date", _dt.now().strftime("%Y-%m-%d"))
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    file_exists = os.path.exists(output_path) and os.path.getsize(output_path) > 0
    if file_exists:
        # guard against schema drift: if the existing file's columns differ from
        # this run's, appending would corrupt it. Roll the old file to a .bak and
        # start fresh instead.
        try:
            existing_cols = pd.read_csv(output_path, nrows=0).columns.tolist()
        except Exception:
            existing_cols = None
        if existing_cols is not None and existing_cols != list(out.columns):
            bak = f"{output_path}.{_dt.now().strftime('%Y%m%d_%H%M%S')}.bak"
            os.replace(output_path, bak)
            print(f"  [schema changed -> archived old results to "
                  f"{os.path.basename(bak)}, starting fresh file]")
            file_exists = False
    out.to_csv(output_path, mode="a", header=not file_exists, index=False)
    return len(out)


# =============================================================================
# DYNAMIC UNIVERSE
# =============================================================================
NSE_HOMEPAGE = "https://www.nseindia.com/"
EQUITY_L_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
INDEX_URLS = {
    "nifty100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "nifty200": "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
    "nifty500": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
}
_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/120.0.0.0 Safari/537.36"),
    "Accept": "text/csv,application/csv,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def _new_session():
    s = requests.Session()
    s.headers.update(_HEADERS)
    try:
        s.get(NSE_HOMEPAGE, timeout=30)   # prime cookies
    except Exception:
        pass
    return s


def fetch_universe(universe="all", timeout=30):
    """Return a sorted list of NSE SYMBOL strings for the chosen universe."""
    s = _new_session()
    if universe == "all":
        url, col = EQUITY_L_URL, "SYMBOL"
    else:
        url, col = INDEX_URLS[universe], "Symbol"
    resp = s.get(url, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(BytesIO(resp.content))
    df.columns = [c.strip() for c in df.columns]
    if col not in df.columns:
        raise RuntimeError(f"Unexpected CSV columns: {list(df.columns)}")
    return (df[col].astype(str).str.strip().replace("", pd.NA)
            .dropna().drop_duplicates().sort_values().tolist())


# =============================================================================
# INDICATORS
# =============================================================================
def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().values


def atr(high, low, close, n=14):
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    return pd.Series(tr).rolling(n).mean().values


# =============================================================================
# STAGED DETECTOR
# =============================================================================
def evaluate_master_setup(df, p):
    """
    Walk the timeline through the six stages in order. Return a result dict on a
    full match, else None. `p` is the params dict built from argparse.
    """
    n = len(df)
    if n < 260:
        return None, "insufficient_history"

    o = df["Open"].values.astype(float)
    h = df["High"].values.astype(float)
    l = df["Low"].values.astype(float)
    c = df["Close"].values.astype(float)
    v = df["Volume"].values.astype(float)

    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    a14 = atr(h, l, c, 14)
    if np.isnan(a14[-1]) or a14[-1] <= 0:
        return None, "no_atr"

    px = float(c[-1])
    hi52 = float(h[-252:].max())
    lo52 = float(l[-252:].min())

    # ---- STAGE 1: Stage-2 uptrend template ----
    if not (px > e50[-1] > e200[-1]):
        return None, "stage1_not_stage2"
    if not (e200[-1] > e200[-21]):
        return None, "stage1_ema200_flat"
    if px < hi52 * 0.75:
        return None, "stage1_far_from_high"
    if px < lo52 * 1.25:
        return None, "stage1_near_low"

    # prior impulse leg: best gain over any ~60-bar window in the lookback.
    # The leg's PEAK must land far enough from 'now' to leave room for the base
    # that follows (stages 2-5). This makes the upmove genuinely the FIRST stage.
    min_base = p["min_base_bars"]
    prior_leg = 0.0
    leg_lo_idx = leg_hi_idx = max(0, n - 250)
    start = max(0, n - 250)
    for i in range(start, n - min_base):
        w = c[i:i + 60]
        if len(w) > 5:
            lo_off = int(np.argmin(w))
            hi_off = int(np.argmax(w))
            hi_idx = i + hi_off
            # low before high = up-leg, AND the peak precedes the base window
            if hi_off > lo_off and hi_idx <= n - min_base:
                g = (w[hi_off] - w[lo_off]) / w[lo_off] * 100.0
                if g > prior_leg:
                    prior_leg = g
                    leg_lo_idx, leg_hi_idx = i + lo_off, hi_idx
    if prior_leg < p["min_prior_leg"]:
        return None, "stage1_weak_prior_leg"

    # ---- STAGE 3: shakeout (undercut EMA50 then reclaim) ----
    # MUST occur AFTER the upmove peak: stages 2-3 follow stage 1, never within
    # it. Bounded below by the shakeout lookback so it stays recent.
    sh_start = max(leg_hi_idx + 1, n - p["shakeout_lookback"])
    shakeout_idx = None
    for i in range(sh_start, n - 2):
        if c[i] < e50[i] and np.any(c[i + 1:] > e50[i + 1:]):
            shakeout_idx = i          # keep latest qualifying undercut
    if shakeout_idx is None:
        return None, "stage3_no_shakeout"

    # first reclaim bar after the shakeout
    reclaim_idx = None
    for i in range(shakeout_idx + 1, n):
        if c[i] > e50[i]:
            reclaim_idx = i
            break
    if reclaim_idx is None:
        return None, "stage3_no_reclaim"

    # ---- STAGE 4: reclaim must be volume-confirmed (MODERATE) ----
    vbase = np.nanmean(v[max(0, reclaim_idx - 50):reclaim_idx])
    reclaim_bullish = c[reclaim_idx] > o[reclaim_idx]
    reclaim_vol_ok = vbase > 0 and v[reclaim_idx] > vbase
    if not (reclaim_bullish and reclaim_vol_ok):
        return None, "stage4_weak_reclaim"

    # ---- STAGE 5: tight range consolidation (ATR-relative) ----
    # The consolidation "base" is the `tight_window` bars ending `breakout_window`
    # bars ago. Freezing the pivot to this base -- NOT a window that includes the
    # latest bars -- is what lets STAGE 6 register a genuine breakout ABOVE it
    # (price can now close over a fixed level, so dist_to_pivot can go negative).
    if not (e20[-1] > e50[-1]):
        return None, "stage5_emas_not_stacked"
    tw = p["tight_window"]
    bw = p["breakout_window"]
    base_end = n - bw                # base EXCLUDES the last `bw` (breakout) bars
    base_beg = base_end - tw
    if base_beg < 1:
        return None, "insufficient_history"
    seg_h = h[base_beg:base_end]
    seg_l = l[base_beg:base_end]
    atr_base = a14[base_end - 1]
    if np.isnan(atr_base) or atr_base <= 0:
        return None, "no_atr"
    price_range = float(seg_h.max() - seg_l.min())
    range_atr = price_range / atr_base
    range_pct = price_range / float(seg_l.min()) * 100.0
    if range_atr > p["max_range_atr"]:
        return None, "stage5_not_tight"
    vol_recent = np.nanmean(v[base_beg:base_end])
    vol_base = np.nanmean(v[-50:])
    vol_dryup = vol_base > 0 and vol_recent < vol_base
    atr_contract = (not np.isnan(a14[base_beg])) and atr_base < a14[base_beg]

    pivot = float(seg_h.max())       # FIXED base resistance = the buy trigger

    # ---- base depth: how deep was the pullback after the prior peak? ----
    # (the infographic's base is a shallow rest near the highs, not a round-trip)
    peak_after_leg = float(h[leg_hi_idx:base_end].max())
    trough_after_leg = float(l[leg_hi_idx:base_end].min())
    base_depth = (peak_after_leg - trough_after_leg) / peak_after_leg * 100.0
    if base_depth > p["max_base_depth"]:
        return None, "base_too_deep"

    # ---- STAGE 2: breakout attempts + "already broke out (and faded)" gate ----
    base_start = leg_hi_idx          # the base begins at the upmove peak
    # Reject only if a CLOSE above the pivot happened BEFORE the base formed
    # (an OLD breakout that has since rolled over). A close above the pivot
    # WITHIN the breakout window is the fresh stage-6 signal we WANT -- kept.
    blb = p["breakout_lookback"]
    if blb > 0:
        pre_lo = max(0, base_beg - blb)
        pre_hi = base_beg
        if pre_hi > pre_lo:
            prior_close_high = float(c[pre_lo:pre_hi].max())
            if prior_close_high > pivot * (1 + p["new_high_tol"] / 100.0):
                return None, "already_broke_out"

    base_h = h[base_start:base_end]
    band_lo = pivot * (1 - p["attempt_band"] / 100.0)
    attempts = int(np.sum(base_h >= band_lo))
    if p["min_attempts"] > 0 and attempts < p["min_attempts"]:
        return None, "stage2_too_few_attempts"

    # ---- STAGE 6: buy point classification ----
    # dist_to_pivot is NEGATIVE once price closes above the fixed base pivot.
    dist_to_pivot = (pivot - px) / pivot * 100.0
    vol50_now = np.nanmean(v[-50:])
    tol = p["new_high_tol"] / 100.0
    # a fresh breakout = a CLOSE above the pivot within the last `bw` bars.
    # Uses a SMALL confirmation buffer (breakout_buffer) so the entry is flagged
    # close to the pivot -- NOT the larger new_high_tol used by the reject gate,
    # which would lag the signal and chase an already-extended price.
    bkt = p["breakout_buffer"] / 100.0
    breakout_idx = None
    for j in range(base_end, n):
        if c[j] > pivot * (1 + bkt):
            breakout_idx = j
            break
    if breakout_idx is not None:
        # TRIGGERED only if the FIRST close above the pivot is the MOST RECENT
        # bar -- i.e. the breakout is TODAY. If it first crossed on an earlier
        # bar, the stock already broke out (now extending) and is NOT a fresh
        # signal for the latest date.
        if breakout_idx != n - 1:
            return None, "broke_out_earlier"
        if dist_to_pivot < -p["proximity"]:
            return None, "stage6_overextended"      # gapped too far past pivot
        if not (vol50_now > 0 and v[breakout_idx] > p["vol_mult"] * vol50_now):
            return None, "stage6_breakout_low_volume"  # "volume is power"
        state = "TRIGGERED"
    elif 0.0 <= dist_to_pivot <= p["proximity"]:
        state = "COILED"
    else:
        return None, "stage6_no_buypoint"
    breakout_date = (df.index[breakout_idx].date().isoformat()
                     if breakout_idx is not None else "")

    # ---- composite quality score ----
    score = 0
    score += 2 if range_atr < p["max_range_atr"] * 0.6 else 1     # tighter is better
    score += 1 if vol_dryup else 0
    score += 1 if atr_contract else 0
    score += 1 if dist_to_pivot <= 3 else 0
    score += 1 if attempts >= 3 else 0
    score += 2 if state == "TRIGGERED" else 0

    result = {
        "state": state,
        "score": score,
        "price": round(px, 2),
        "pivot": round(pivot, 2),
        "dist_to_pivot_pct": round(dist_to_pivot, 2),
        "range_pct": round(range_pct, 2),
        "range_atr": round(range_atr, 2),
        "prior_leg_pct": round(prior_leg, 1),
        "base_depth_pct": round(base_depth, 1),
        "attempts": attempts,
        "pct_below_52wh": round((hi52 - px) / hi52 * 100.0, 1),
        "vol_dryup": vol_dryup,
        "atr_contract": atr_contract,
        "reclaim_vol_ok": reclaim_vol_ok,
        "base_start_date": df.index[base_start].date().isoformat(),
        "shakeout_date": df.index[shakeout_idx].date().isoformat(),
        "reclaim_date": df.index[reclaim_idx].date().isoformat(),
        "breakout_date": breakout_date,
        # ---- internal stage indices (for charting; dropped before CSV write) ----
        "_shakeout_idx": int(shakeout_idx),
        "_reclaim_idx": int(reclaim_idx),
        "_base_start_idx": int(base_start),
        "_tight_start_idx": int(base_beg),
        "_base_end_idx": int(base_end),
        "_breakout_idx": int(breakout_idx) if breakout_idx is not None else -1,
        "_leg_lo_idx": int(leg_lo_idx),
        "_leg_hi_idx": int(leg_hi_idx),
        "_n": int(n),
    }
    return result, None


# =============================================================================
# PER-STOCK SCAN
# =============================================================================
def scan_symbol(symbol, p):
    try:
        df = yf.download(f"{symbol}.NS", period=f"{p['years']}y", interval="1d",
                         progress=False, auto_adjust=False, threads=False)
        if df.empty:
            return None, "download_failed"
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [x[0] for x in df.columns]
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        result, reason = evaluate_master_setup(df, p)
        if result is None:
            return None, reason
        result["symbol"] = symbol
        return result, None
    except Exception:
        return None, "download_failed"


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Master Setup Scanner (NSE)")
    ap.add_argument("--mode", choices=["both", "coiled", "triggered"], default="both")
    ap.add_argument("--universe", choices=["all", "nifty500", "nifty200", "nifty100"],
                    default="all")
    ap.add_argument("--years", type=int, default=2)
    ap.add_argument("--min-prior-leg", type=float, default=30.0)
    ap.add_argument("--shakeout-lookback", type=int, default=70)
    ap.add_argument("--min-base-bars", type=int, default=15,
                    help="Min bars between the upmove peak and now, so the base "
                         "(stages 2-5) forms AFTER the upmove, not within it. "
                         "(default 15)")
    ap.add_argument("--tight-window", type=int, default=12)
    ap.add_argument("--breakout-window", type=int, default=3,
                    help="Bars excluded from the end of the base so the pivot is "
                         "a CLEAN consolidation high (not polluted by the breakout "
                         "thrust/wicks). TRIGGERED still fires only when the FIRST "
                         "close above the pivot is the most recent bar (today). "
                         "(default 3)")
    ap.add_argument("--max-range-atr", type=float, default=5.0)
    ap.add_argument("--max-base-depth", type=float, default=100.0,
                    help="Max pullback depth %% after the prior peak. Default 100 "
                         "(off). Set ~20-25 to keep only shallow bases near the "
                         "highs (like the idealized drawing).")
    ap.add_argument("--proximity", type=float, default=6.0)
    ap.add_argument("--breakout-lookback", type=int, default=45,
                    help="Bars before the tight window to check for a prior "
                         "higher high. If one exists, the stock already broke "
                         "out (range is a pullback) and is rejected. 0 = off. "
                         "(default 45)")
    ap.add_argument("--new-high-tol", type=float, default=1.0,
                    help="%% tolerance for the prior-high (already-broke-out) "
                         "check (default 1.0)")
    ap.add_argument("--breakout-buffer", type=float, default=0.25,
                    help="%% a close must clear the pivot by to confirm a stage-6 "
                         "breakout (TRIGGERED). Small so the entry is near the "
                         "pivot, not chasing. (default 0.25)")
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--attempt-band", type=float, default=4.0)
    ap.add_argument("--min-attempts", type=int, default=0)
    ap.add_argument("--min-score", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--output", type=str,
                    default=r"C:\Arindam\VSCode\Python\Scanners\master_setup_results.csv")
    ap.add_argument("--symbols", type=str, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    p = {
        "years": args.years,
        "min_prior_leg": args.min_prior_leg,
        "shakeout_lookback": args.shakeout_lookback,
        "min_base_bars": args.min_base_bars,
        "tight_window": args.tight_window,
        "breakout_window": args.breakout_window,
        "max_range_atr": args.max_range_atr,
        "max_base_depth": args.max_base_depth,
        "proximity": args.proximity,
        "breakout_lookback": args.breakout_lookback,
        "new_high_tol": args.new_high_tol,
        "breakout_buffer": args.breakout_buffer,
        "vol_mult": args.vol_mult,
        "attempt_band": args.attempt_band,
        "min_attempts": args.min_attempts,
    }

    # ---- Universe ----
    if args.symbols:
        universe = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        print(f"\nScanning {len(universe)} symbols from --symbols (fetch skipped)")
    else:
        print(f"\nFetching universe '{args.universe}' ...", end=" ", flush=True)
        try:
            universe = fetch_universe(args.universe)
        except Exception as e:
            print("FAILED")
            print(f"\nCould not fetch universe: {e}")
            print("Pass --symbols ABC,XYZ to scan manually.")
            return
        if not universe:
            print("0 symbols"); return
        print(f"OK — {len(universe)} symbols")

    print(f"  mode            : {args.mode}")
    print(f"  prior leg       : >= {args.min_prior_leg}%")
    print(f"  shakeout window : last {args.shakeout_lookback} bars, volume-confirmed reclaim")
    print(f"  tightness       : range <= {args.max_range_atr} ATR over {args.tight_window} bars")
    print(f"  COILED band     : within {args.proximity}% below pivot")
    print(f"  TRIGGERED vol   : > {args.vol_mult}x 50d avg on breakout")
    print(f"  lookback        : {args.years}y daily · workers {args.workers}\n")

    results, skips = [], {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(scan_symbol, s, p): s for s in universe}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Scanning"):
            sym = futs[fut]
            r, reason = fut.result()
            if r is not None:
                results.append(r)
            else:
                skips[reason] = skips.get(reason, 0) + 1
                if args.verbose and reason not in ("download_failed",):
                    tqdm.write(f"  {sym:14s} -> {reason}")

    # ---- filter by mode & score ----
    if args.mode != "both":
        results = [r for r in results if r["state"].lower() == args.mode]
    if args.min_score > 0:
        results = [r for r in results if r["score"] >= args.min_score]

    print("\n=== Scan summary ===")
    print(f"  matched : {len(results)}")
    for reason, cnt in sorted(skips.items(), key=lambda x: -x[1])[:6]:
        print(f"  {reason:28s} : {cnt}")
    print(f"  total   : {len(universe)}")

    if not results:
        print("\nNo matches. Try: --max-range-atr 6 --proximity 8 --min-prior-leg 20")
        return

    cols = ["symbol", "state", "score", "price", "pivot", "dist_to_pivot_pct",
            "range_pct", "range_atr", "prior_leg_pct", "base_depth_pct", "attempts",
            "pct_below_52wh", "vol_dryup", "atr_contract", "reclaim_vol_ok",
            "base_start_date", "shakeout_date", "reclaim_date", "breakout_date"]
    df_out = pd.DataFrame(results)[cols].sort_values(
        ["state", "score", "dist_to_pivot_pct"], ascending=[True, False, True]
    ).reset_index(drop=True)

    n_app = append_with_date(df_out, args.output)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", None)
    show = df_out[["symbol", "state", "score", "price", "pivot", "dist_to_pivot_pct",
                   "range_atr", "prior_leg_pct", "attempts", "vol_dryup", "reclaim_vol_ok"]]
    print(f"\n=== {len(df_out)} Master Setup candidate(s) ===\n")
    print(show.to_string(index=False))
    print(f"\nAppended {n_app} row(s) with today's date -> {args.output}")


if __name__ == "__main__":
    main()
