"""
==============================================================================
  MASTER SETUP CHART  -  annotated formation graphics
==============================================================================

Companion to master_setup_scanner.py. For any symbol that matches the setup,
this re-runs the staged detector to recover the exact stage bar-indices, then
draws the six numbered phases from the "MASTER IN ONE SETUP" infographic onto a
dark-theme candlestick chart with EMA20/50/200 and a volume panel:

   1 STRONG UPMOVE          (run-up into the base)
   2 BREAKOUT ATTEMPTS      (pivot / resistance line across the base)
   3 SHAKEOUT               (bar that undercut EMA50)
   4 RECLAIM ON VOLUME      (bar that reclaimed EMA50)
   5 TIGHT RANGE            (shaded consolidation box)
   6 BUY POINT              (pivot breakout line)

USAGE:
  python master_setup_chart.py --symbols LALPATHLAB,MEDANTA,CRAFTSMAN
  python master_setup_chart.py --from-csv master_setup_results.csv --top 5
  python master_setup_chart.py --symbols MEDANTA --outdir master_setup_charts

Charts are written as PNGs to --outdir (default: Scanners/master_setup_charts).
==============================================================================
"""

import argparse
import io
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import yfinance as yf

from master_setup_scanner import ema, atr, evaluate_master_setup

# ---- dark theme (matches the Swing_Strategy chart style) ----
BG      = "#0e1117"
GRID    = "#2a2e39"
FG      = "#d1d4dc"
UP      = "#26a69a"
DOWN    = "#ef5350"
E20_C   = "#f5a623"   # orange
E50_C   = "#ef5350"   # red   (the "key EMA" of the shakeout)
E200_C  = "#4a90e2"   # blue
PIVOT_C = "#ffd54f"   # amber
BOX_C   = "#3d5afe"

DEFAULT_PARAMS = {
    "years": 2, "min_prior_leg": 30.0, "shakeout_lookback": 70,
    "min_base_bars": 15, "tight_window": 12, "breakout_window": 3,
    "max_range_atr": 5.0, "max_base_depth": 100.0, "proximity": 6.0,
    "vol_mult": 1.5, "attempt_band": 4.0, "min_attempts": 0,
    "breakout_lookback": 45, "new_high_tol": 1.0, "breakout_buffer": 0.25,
}


def _download(symbol, years):
    df = yf.download(f"{symbol}.NS", period=f"{years}y", interval="1d",
                     progress=False, auto_adjust=False, threads=False)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [x[0] for x in df.columns]
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def _candles(ax, o, h, l, c, x):
    """Draw OHLC candlesticks at integer x-positions."""
    for i in x:
        up = c[i] >= o[i]
        col = UP if up else DOWN
        ax.plot([i, i], [l[i], h[i]], color=col, linewidth=0.7, zorder=2)
        lo, hi = (o[i], c[i]) if up else (c[i], o[i])
        ax.add_patch(Rectangle((i - 0.3, lo), 0.6, max(hi - lo, 1e-6),
                               facecolor=col, edgecolor=col, linewidth=0.5, zorder=3))


def _build_fig(symbol, params):
    """Build the annotated figure. Returns (fig, reason). fig is None on skip."""
    df = _download(symbol, params["years"])
    if df is None:
        return None, "download_failed"
    res, reason = evaluate_master_setup(df, params)
    if res is None:
        return None, reason

    o = df["Open"].values.astype(float)
    h = df["High"].values.astype(float)
    l = df["Low"].values.astype(float)
    c = df["Close"].values.astype(float)
    v = df["Volume"].values.astype(float)
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    vma50 = pd.Series(v).rolling(50).mean().values

    n = res["_n"]
    sh, rc = res["_shakeout_idx"], res["_reclaim_idx"]
    bstart, tstart = res["_base_start_idx"], res["_tight_start_idx"]
    leg_lo, leg_hi = res["_leg_lo_idx"], res["_leg_hi_idx"]
    pivot = res["pivot"]

    # plot window: start a little before the qualifying up-leg so stage 1 is
    # actually visible (the up-leg can be well before the base)
    p0 = max(0, min(leg_lo, bstart) - 15)
    idx = np.arange(p0, n)

    fig, (axp, axv) = plt.subplots(
        2, 1, figsize=(15, 9), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1]}, facecolor=BG)
    for ax in (axp, axv):
        ax.set_facecolor(BG)
        ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)
        ax.tick_params(colors=FG, labelsize=9)
        for s in ax.spines.values():
            s.set_color(GRID)

    # ---- price panel ----
    _candles(axp, o, h, l, c, idx)
    axp.plot(idx, e20[p0:n],  color=E20_C,  lw=1.2, label="EMA20", zorder=4)
    axp.plot(idx, e50[p0:n],  color=E50_C,  lw=1.4, label="EMA50 (key)", zorder=4)
    axp.plot(idx, e200[p0:n], color=E200_C, lw=1.2, label="EMA200", zorder=4)

    # pivot / buy-point line (stage 6)
    axp.axhline(pivot, color=PIVOT_C, lw=1.3, ls="--", alpha=0.9, zorder=3)
    axp.text(n - 1, pivot, f"  pivot {pivot:.0f}", color=PIVOT_C,
             va="center", ha="left", fontsize=9, fontweight="bold")

    # tight-range box (stage 5) -- the FIXED base, ending before the breakout bars
    bend = res.get("_base_end_idx", n)
    brk = res.get("_breakout_idx", -1)
    seg_h = h[tstart:bend].max()
    seg_l = l[tstart:bend].min()
    axp.add_patch(Rectangle((tstart - 0.5, seg_l), (bend - 1) - (tstart - 0.5),
                            seg_h - seg_l, facecolor=BOX_C, alpha=0.12,
                            edgecolor=BOX_C, lw=1.2, ls="--", zorder=1))

    yr = h[p0:n].max() - l[p0:n].min()   # y-range for offset placement

    def note(i, price, text, dy, color):
        axp.annotate(text, xy=(i, price), xytext=(i, price + dy),
                     color=color, fontsize=9, fontweight="bold", ha="center",
                     arrowprops=dict(arrowstyle="->", color=color, lw=1.2), zorder=6)

    # 1 STRONG UPMOVE  (draw a fat arrow along the actual qualifying up-leg)
    axp.annotate("", xy=(leg_hi, h[leg_hi]), xytext=(leg_lo, l[leg_lo]),
                 arrowprops=dict(arrowstyle="-|>", color="#9ccc65", lw=2.2,
                                 alpha=0.9), zorder=5)
    axp.text((leg_lo + leg_hi) / 2, l[leg_lo] - yr * 0.02,
             f"1  STRONG UPMOVE (+{res['prior_leg_pct']:.0f}%)",
             color="#9ccc65", fontsize=10, fontweight="bold", ha="center",
             va="top", zorder=6)
    # 2 BREAKOUT ATTEMPTS (label on the pivot line over the base)
    axp.text((bstart + n) // 2, pivot + yr * 0.02, "2  breakout attempts",
             color=PIVOT_C, fontsize=9, ha="center", zorder=6)
    # 3 SHAKEOUT
    note(sh, l[sh], "3  SHAKEOUT\n(below EMA50)", -yr * 0.13, DOWN)
    # 4 RECLAIM
    note(rc, h[rc], "4  RECLAIM\n+volume", yr * 0.12, UP)
    # 5 TIGHT RANGE
    axp.text((tstart + bend - 1) / 2, seg_h + yr * 0.03, "5  tight range",
             color="#8ea2ff", fontsize=9, ha="center", fontweight="bold", zorder=6)
    # 6 BUY POINT -- if TRIGGERED, point to the actual breakout bar (above pivot)
    if brk >= 0:
        note(brk, h[brk], "6  BREAKOUT\n(TRIGGERED)", yr * 0.16, "#69f0ae")
    else:
        note(n - 1, pivot, "6  BUY POINT", yr * 0.18, PIVOT_C)

    state = res["state"]
    d = res["dist_to_pivot_pct"]
    rel = f"{abs(d):.1f}% {'below' if d >= 0 else 'ABOVE'} pivot"
    title = (f"{symbol}   [{state}]   score {res['score']}   "
             f"price {res['price']:.1f}  ·  {rel}  ·  "
             f"base range {res['range_atr']:.1f} ATR  ·  base depth {res['base_depth_pct']:.0f}%  ·  "
             f"prior leg +{res['prior_leg_pct']:.0f}%")
    axp.set_title(title, color=FG, fontsize=12, fontweight="bold", pad=12)
    axp.set_ylabel("Price (INR)", color=FG)
    leg = axp.legend(loc="upper left", framealpha=0.2, fontsize=9)
    for t in leg.get_texts():
        t.set_color(FG)

    # ---- volume panel ----
    vcols = [UP if c[i] >= o[i] else DOWN for i in idx]
    axv.bar(idx, v[p0:n], color=vcols, width=0.7, alpha=0.8, zorder=2)
    axv.plot(idx, vma50[p0:n], color=E20_C, lw=1.1, label="Vol MA50", zorder=3)
    # highlight the reclaim-bar volume (stage 4 confirmation)
    if p0 <= rc < n:
        axv.bar([rc], [v[rc]], color="#ffffff", width=0.7, alpha=0.9,
                edgecolor=UP, lw=1.2, zorder=4)
    axv.set_ylabel("Volume", color=FG)
    lv = axv.legend(loc="upper left", framealpha=0.2, fontsize=8)
    for t in lv.get_texts():
        t.set_color(FG)

    # x tick dates (thin them out)
    step = max(1, len(idx) // 12)
    ticks = list(idx[::step])
    axv.set_xticks(ticks)
    axv.set_xticklabels([df.index[i].strftime("%b'%y") for i in ticks],
                        rotation=0, color=FG, fontsize=8)
    axv.set_xlim(p0 - 1, n + 4)

    fig.tight_layout()
    return fig, None


def build_chart(symbol, params, outdir):
    fig, reason = _build_fig(symbol, params)
    if fig is None:
        return None, reason
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{symbol}_master_setup.png")
    fig.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)
    return path, None


def render_chart_png(symbol, params):
    """Return (png_bytes, None) on success, or (None, reason)."""
    fig, reason = _build_fig(symbol, params)
    if fig is None:
        return None, reason
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=BG)
    plt.close(fig)
    return buf.getvalue(), None


def main():
    ap = argparse.ArgumentParser(description="Annotated Master Setup charts")
    ap.add_argument("--symbols", type=str, default=None,
                    help="Comma-separated symbols to chart")
    ap.add_argument("--from-csv", type=str, default=None,
                    help="Read symbols from a master_setup_results.csv")
    ap.add_argument("--top", type=int, default=10,
                    help="With --from-csv, chart the top-N by score")
    ap.add_argument("--outdir", type=str,
                    default=r"C:\Arindam\VSCode\Python\Scanners\master_setup_charts")
    args = ap.parse_args()

    if args.symbols:
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    elif args.from_csv:
        try:
            d = pd.read_csv(args.from_csv)
        except pd.errors.ParserError:
            # tolerate a schema-drifted cumulative file: keep only well-formed rows
            d = pd.read_csv(args.from_csv, engine="python", on_bad_lines="skip")
            print("  [note] results CSV had mixed schemas; skipped malformed rows.")
        if "scan_date" in d.columns:
            d = d[d["scan_date"] == d["scan_date"].max()]
        # rank by proximity to the buy point: smallest distance-to-pivot first
        d = d.sort_values("dist_to_pivot_pct", ascending=True).head(args.top)
        syms = d["symbol"].astype(str).str.upper().tolist()
        print(f"Top {len(syms)} by distance-to-pivot (closest first): "
              f"{', '.join(syms)}\n")
    else:
        print("Provide --symbols A,B or --from-csv results.csv")
        return

    print(f"Charting {len(syms)} symbol(s) -> {args.outdir}\n")
    for s in syms:
        path, reason = build_chart(s, DEFAULT_PARAMS, args.outdir)
        if path:
            print(f"  {s:14s} OK   {path}")
        else:
            print(f"  {s:14s} skip ({reason})")


if __name__ == "__main__":
    main()
