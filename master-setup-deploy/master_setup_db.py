"""Neon/Postgres persistence for the Master Setup UI. All access goes through
these helpers; every function takes an open psycopg2 connection except get_conn().
"""
import os

import numpy as np

# Candidate columns in table order (must match SCHEMA and INSERT below).
CANDIDATE_COLS = [
    "symbol", "state", "score", "price", "pivot", "dist_to_pivot_pct",
    "range_pct", "range_atr", "prior_leg_pct", "base_depth_pct", "attempts",
    "pct_below_52wh", "vol_dryup", "atr_contract", "reclaim_vol_ok",
    "base_start_date", "shakeout_date", "reclaim_date", "breakout_date",
]


def _native(v):
    """Coerce numpy scalars (bool_/int64/float64) to native Python types —
    psycopg2 cannot adapt numpy types."""
    return v.item() if isinstance(v, np.generic) else v


def candidate_tuple(scan_date, d):
    """(scan_date, *CANDIDATE_COLS) tuple from a scanner result dict.
    Missing keys -> None so partial dicts never raise; numpy scalars are
    coerced to native Python types for psycopg2."""
    return (scan_date,) + tuple(_native(d.get(c)) for c in CANDIDATE_COLS)


import psycopg2
import psycopg2.extras

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    scan_date    DATE PRIMARY KEY,
    run_ts       TIMESTAMPTZ NOT NULL,
    universe     TEXT NOT NULL,
    n_triggered  INT NOT NULL DEFAULT 0,
    n_coiled     INT NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS candidates (
    scan_date         DATE NOT NULL REFERENCES scans(scan_date) ON DELETE CASCADE,
    symbol TEXT NOT NULL, state TEXT NOT NULL, score INT, price NUMERIC,
    pivot NUMERIC, dist_to_pivot_pct NUMERIC, range_pct NUMERIC, range_atr NUMERIC,
    prior_leg_pct NUMERIC, base_depth_pct NUMERIC, attempts INT,
    pct_below_52wh NUMERIC, vol_dryup BOOLEAN, atr_contract BOOLEAN,
    reclaim_vol_ok BOOLEAN, base_start_date TEXT, shakeout_date TEXT,
    reclaim_date TEXT, breakout_date TEXT,
    PRIMARY KEY (scan_date, symbol)
);
CREATE TABLE IF NOT EXISTS charts (
    scan_date DATE NOT NULL, symbol TEXT NOT NULL, png BYTEA NOT NULL,
    PRIMARY KEY (scan_date, symbol),
    FOREIGN KEY (scan_date, symbol)
        REFERENCES candidates(scan_date, symbol) ON DELETE CASCADE
);
"""


def get_conn(dsn=None):
    return psycopg2.connect(dsn or os.environ["DATABASE_URL"])


def init_schema(conn):
    with conn.cursor() as cur:
        cur.execute(SCHEMA)
    conn.commit()


def save_scan(conn, scan_date, run_ts, universe, results, charts):
    """Upsert one scan: replace any existing rows for scan_date, then insert."""
    n_trig = sum(1 for r in results if r.get("state") == "TRIGGERED")
    n_coil = sum(1 for r in results if r.get("state") == "COILED")
    cols_sql = ", ".join(CANDIDATE_COLS)
    ph = ", ".join(["%s"] * (1 + len(CANDIDATE_COLS)))
    with conn.cursor() as cur:
        cur.execute("DELETE FROM scans WHERE scan_date = %s", (scan_date,))
        cur.execute(
            "INSERT INTO scans (scan_date, run_ts, universe, n_triggered, n_coiled)"
            " VALUES (%s,%s,%s,%s,%s)",
            (scan_date, run_ts, universe, n_trig, n_coil))
        if results:
            psycopg2.extras.execute_batch(
                cur,
                f"INSERT INTO candidates (scan_date, {cols_sql}) VALUES ({ph})",
                [candidate_tuple(scan_date, r) for r in results])
        for sym, png in charts.items():
            cur.execute(
                "INSERT INTO charts (scan_date, symbol, png) VALUES (%s,%s,%s)",
                (scan_date, sym, psycopg2.Binary(png)))
    conn.commit()


def prune(conn, keep=7):
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM scans WHERE scan_date NOT IN "
            "(SELECT scan_date FROM scans ORDER BY scan_date DESC LIMIT %s)",
            (keep,))
    conn.commit()


def list_dates(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT scan_date FROM scans ORDER BY scan_date DESC")
        return [r[0] for r in cur.fetchall()]


def results_for(conn, scan_date):
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            f"SELECT {', '.join(CANDIDATE_COLS)} FROM candidates "
            "WHERE scan_date = %s ORDER BY dist_to_pivot_pct ASC", (scan_date,))
        return [dict(r) for r in cur.fetchall()]


def chart_png(conn, scan_date, symbol):
    with conn.cursor() as cur:
        cur.execute("SELECT png FROM charts WHERE scan_date=%s AND symbol=%s",
                    (scan_date, symbol))
        row = cur.fetchone()
    return bytes(row[0]) if row else None
