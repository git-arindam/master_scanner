"""
Headless scan -> Neon publisher for the Master Setup scanner.

Runs the scan LOCALLY (where yfinance/Kite data is reliable on a residential IP)
and writes results + pre-rendered chart PNGs to Neon Postgres. The Render web app
is a read-only VIEWER of the same Neon DB, so results appear there automatically.

This is the single source of the scan-and-persist logic: the web app's background
worker (master_setup_ui._worker) also calls publish_scan(), so there is exactly one
implementation.

USAGE (local, DATABASE_URL must point at your Neon DB):
  set "DATABASE_URL=postgresql://...neon...?sslmode=require&channel_binding=require"
  python master_setup_publish.py --universe nifty500

Schedule it daily with Windows Task Scheduler (after market close) the same way as
the RSI screen; the Render page then shows the latest scan with no cloud scanning.
"""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed

import master_setup_db as db
import master_setup_scanner as ms
import master_setup_chart as mc      # importing sets matplotlib Agg backend


def publish_scan(universe="nifty500", workers=6, params=None, progress=None):
    """Scan `universe`, render charts, persist to Neon, prune to 7 dates.

    progress(**kw) is called with keys stage/done/total/failed/message for live
    reporting (the web worker updates its JOB dict; the CLI prints).
    Returns a summary dict.
    """
    params = params or dict(mc.DEFAULT_PARAMS)

    def emit(**kw):
        if progress:
            progress(**kw)

    syms = ms.fetch_universe(universe)
    total = len(syms)
    emit(stage="scanning", done=0, total=total, failed=0,
         message=f"Scanning {total} symbols ...")

    results, failed = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(ms.scan_symbol, s, params): s for s in syms}
        done = 0
        for f in as_completed(futs):
            done += 1
            r, reason = f.result()
            if r is not None:
                results.append(r)
            elif reason == "download_failed":
                failed += 1
            if done % 5 == 0 or done == total:
                emit(stage="scanning", done=done, total=total, failed=failed,
                     message=f"Scanning {total} — {done}/{total} done, {failed} blocked")

    emit(stage="charting", done=total, total=total, failed=failed,
         message=f"Rendering {len(results)} charts ...")
    charts = {}
    for r in results:
        png, _ = mc.render_chart_png(r["symbol"], params)
        if png is not None:
            charts[r["symbol"]] = png

    conn = db.get_conn()
    try:
        scan_date = dt.date.today()
        db.save_scan(conn, scan_date, dt.datetime.now(dt.timezone.utc),
                     universe, results, charts)
        db.prune(conn, keep=7)
    finally:
        conn.close()

    n_trig = sum(1 for r in results if r["state"] == "TRIGGERED")
    n_coil = sum(1 for r in results if r["state"] == "COILED")
    return {"n_triggered": n_trig, "n_coiled": n_coil, "failed": failed,
            "total": total, "results": results}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Scan and publish to Neon")
    ap.add_argument("--universe", default="nifty500",
                    choices=["all", "nifty500", "nifty200", "nifty100"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    def prog(**kw):
        msg = kw.get("message")
        if msg:
            print(msg, flush=True)

    s = publish_scan(args.universe, args.workers, progress=prog)
    print(f"Done -> {s['n_triggered']} triggered, {s['n_coiled']} coiled, "
          f"{s['failed']}/{s['total']} blocked. Saved to Neon.")


if __name__ == "__main__":
    main()
