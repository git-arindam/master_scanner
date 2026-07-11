"""Flask UI over the Master Setup scanner. Viewing reads only from Neon. A scan
can run in a background thread (local use); on Render set VIEWER_ONLY=1 to make
the deployment read-only (scans run locally via master_setup_publish and sync
through Neon)."""
import argparse
import os
import threading
import datetime as dt

import matplotlib
matplotlib.use("Agg")

from flask import Flask, Response, jsonify, render_template_string, request

import master_setup_db as db
import master_setup_scanner as ms   # kept so tests can monkeypatch ui.ms.*
import master_setup_chart as mc     # kept so tests can monkeypatch ui.mc.*
import master_setup_publish as mp

VIEWER_ONLY = bool(os.environ.get("VIEWER_ONLY"))

app = Flask(__name__)

_LOCK = threading.Lock()
JOB = {"running": False, "stage": "idle", "done": 0, "total": 0,
       "message": "Idle. Click Run scan.", "error": None,
       "n_triggered": 0, "n_coiled": 0, "failed": 0}

_THREAD = None


def _set(**kw):
    with _LOCK:
        JOB.update(kw)


def _worker(universe):
    _set(running=True, stage="scanning", done=0, total=0, error=None,
         message="Fetching universe ...", n_triggered=0, n_coiled=0, failed=0)
    try:
        def prog(**kw):                       # stream publish_scan progress into JOB
            _set(**{k: v for k, v in kw.items()
                    if k in ("stage", "done", "total", "failed", "message")})
        s = mp.publish_scan(universe, progress=prog)
        msg = f"Done — {s['n_triggered']} triggered, {s['n_coiled']} coiled."
        if s["failed"] > s["total"] // 2:
            msg += (f"  WARNING: Yahoo blocked {s['failed']}/{s['total']} symbols — "
                    "run the scan locally (residential IP) for full results.")
        _set(running=False, stage="done", n_triggered=s["n_triggered"],
             n_coiled=s["n_coiled"], failed=s["failed"], message=msg)
    except Exception as e:
        _set(running=False, stage="error", error=f"{type(e).__name__}: {e}",
             message=f"Scan failed: {type(e).__name__}: {e}")


@app.route("/api/config")
def api_config():
    return jsonify({"viewer_only": VIEWER_ONLY})


@app.route("/api/run", methods=["POST"])
def api_run():
    global _THREAD
    if VIEWER_ONLY:
        return jsonify({"error": "This deployment is read-only. "
                        "Scans run locally and sync via the database."}), 403
    with _LOCK:
        if JOB["running"]:
            return jsonify({"error": "A scan is already running."}), 409
        JOB["running"] = True
    universe = (request.get_json(silent=True) or {}).get("universe", "nifty500")
    _THREAD = threading.Thread(target=_worker, args=(universe,), daemon=True)
    _THREAD.start()
    return jsonify({"started": True}), 202


def _await_job():
    if _THREAD is not None:
        _THREAD.join(timeout=30)


def _init_db():
    conn = db.get_conn()
    db.init_schema(conn)
    conn.close()


try:
    _init_db()
except Exception as e:
    print(f"[warn] DB init failed at startup: {type(e).__name__}: {e}")


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/api/status")
def api_status():
    with _LOCK:
        return jsonify(dict(JOB))


def _with_conn(fn):
    conn = db.get_conn()
    try:
        return fn(conn)
    finally:
        conn.close()


@app.route("/api/dates")
def api_dates():
    dates = _with_conn(lambda c: db.list_dates(c))
    return jsonify([d.isoformat() for d in dates])


@app.route("/api/results/<scan_date>")
def api_results(scan_date):
    sd = dt.date.fromisoformat(scan_date)
    rows = _with_conn(lambda c: db.results_for(c, sd))
    for r in rows:
        for k, v in list(r.items()):
            if hasattr(v, "is_finite"):
                r[k] = float(v)
    return jsonify(rows)


@app.route("/api/chart/<scan_date>/<symbol>")
def api_chart(scan_date, symbol):
    sd = dt.date.fromisoformat(scan_date)
    png = _with_conn(lambda c: db.chart_png(c, sd, symbol.upper()))
    if png is None:
        return Response("chart unavailable", status=404)
    return Response(png, mimetype="image/png")


INDEX_HTML = r"""
<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Master Setup Scanner</title>
<style>
 :root{--bg:#0e1117;--panel:#161b22;--grid:#2a2e39;--fg:#d1d4dc;--mut:#8b949e;
   --up:#26a69a;--down:#ef5350;--amber:#ffca28;}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);
   font-family:Segoe UI,Roboto,Helvetica,Arial,sans-serif;font-size:14px}
 header{display:flex;align-items:center;gap:14px;padding:12px 16px;
   background:var(--panel);border-bottom:1px solid var(--grid);flex-wrap:wrap}
 h1{font-size:16px;margin:0;font-weight:700}
 select,button{background:#21262d;color:var(--fg);border:1px solid var(--grid);
   border-radius:6px;padding:6px 12px;font-size:13px;cursor:pointer}
 button.primary{background:#238636;border-color:#2ea043;font-weight:600}
 button:disabled{opacity:.5;cursor:default}
 #bar{flex:1;min-width:160px;height:8px;background:#21262d;border-radius:4px;
   overflow:hidden;display:none} #barfill{height:100%;width:0;background:var(--up)}
 #msg{color:var(--mut);font-size:12px;min-width:180px}
 #dateBar{display:flex;gap:6px;padding:10px 16px;flex-wrap:wrap}
 #dateBar button{padding:4px 10px} #dateBar button.sel{background:#1f6feb;border-color:#1f6feb}
 #filters{padding:0 16px 10px;display:flex;gap:6px}
 #filters button.sel{background:#1f6feb;border-color:#1f6feb}
 .wrap{overflow-x:auto;padding:0 16px 24px}
 table{border-collapse:collapse;width:100%;min-width:900px}
 th,td{padding:7px 10px;border:1px solid var(--grid);text-align:right;white-space:nowrap}
 th:first-child,td:first-child{text-align:left} th{background:#1c2128;cursor:help;font-weight:600}
 tr.trig{background:rgba(38,166,154,.12)} tr.coil{background:rgba(255,202,40,.08)}
 td.sym a{color:#58a6ff;text-decoration:none;font-weight:600}
 .pill{padding:1px 7px;border-radius:10px;font-size:11px;font-weight:700}
 .pill.trig{background:#0f5132;color:#7ee2b8} .pill.coil{background:#5c4a03;color:var(--amber)}
 #modal{position:fixed;inset:0;background:rgba(0,0,0,.8);display:none;
   align-items:center;justify-content:center;padding:20px;z-index:9}
 #modal .box{background:var(--panel);border:1px solid var(--grid);border-radius:8px;
   max-width:96vw;max-height:94vh;overflow:auto;padding:12px}
 #modal img{max-width:100%;display:block} #modal .hd{display:flex;justify-content:space-between;
   align-items:center;margin-bottom:8px} #modal a{color:#58a6ff;margin-left:12px;font-size:12px}
 .empty{color:var(--mut);padding:30px 16px}
</style></head><body>
<header>
  <h1>Master Setup Scanner</h1>
  <select id="uni">
    <option value="nifty500" selected>Nifty 500</option>
    <option value="nifty200">Nifty 200</option>
    <option value="nifty100">Nifty 100</option>
  </select>
  <button class="primary" id="run">Run scan</button>
  <div id="bar"><div id="barfill"></div></div>
  <div id="msg">Idle.</div>
</header>
<div id="dateBar"></div>
<div id="filters">
  <button data-f="all" class="sel">All</button>
  <button data-f="TRIGGERED">Triggered</button>
  <button data-f="COILED">Coiled</button>
</div>
<div class="wrap"><table id="tbl"></table></div>
<div class="empty" id="empty"></div>
<div id="modal"><div class="box">
  <div class="hd"><b id="mtitle"></b><span>
    <a id="mtv" target="_blank">TradingView</a>
    <a id="msc" target="_blank">Screener</a>
    <a href="#" id="mclose">✕ close</a></span></div>
  <img id="mimg"></div></div>
<script>
const COLS = [
 ["symbol","NSE ticker — click to open the annotated 6-stage chart"],
 ["state","TRIGGERED = broke out on this date; COILED = coiling under the pivot (watchlist)"],
 ["score","Composite quality 0–8: tighter base, volume dry-up, clean shakeout, breakout add points"],
 ["price","Latest close (₹)"],
 ["pivot","Buy-trigger level — the high of the pre-breakout consolidation base"],
 ["dist_to_pivot_pct","% from the pivot; positive = still below (coiling), negative = closed above (broke out)"],
 ["range_atr","Base tightness in ATRs — smaller = tighter coil"],
 ["prior_leg_pct","Size of the Stage-1 strong upmove that started the trend (%)"],
 ["base_depth_pct","Pullback depth after the peak — shallow = clean rest near highs"],
 ["attempts","Bars that tested the pivot resistance (breakout attempts in the base)"],
 ["pct_below_52wh","How far the price is below its 52-week high (%)"],
 ["vol_dryup","Volume contracted during the base (quiet accumulation)"],
 ["atr_contract","Volatility (ATR) contracting into the coil"],
 ["reclaim_vol_ok","The shakeout's EMA50 reclaim came on above-average volume"],
 ["shakeout_date","Date price undercut the 50-EMA (Stage 3)"],
 ["reclaim_date","Date price reclaimed the 50-EMA on volume (Stage 4)"],
 ["breakout_date","Date price closed above the pivot (Stage 6); blank if still coiling"],
];
let curDate=null, rows=[], filter="all";
const $=s=>document.querySelector(s);
function esc(s){return String(s).replace(/[&<>"']/g,c=>(
  {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function safeSym(s){return /^[A-Za-z0-9&._-]{1,25}$/.test(String(s))?String(s):"";}
function fmt(v){ if(v===null||v===undefined||v==="")return "";
  if(v===true)return "✓"; if(v===false)return "·";
  if(typeof v==="number")return Number.isInteger(v)?String(v):v.toFixed(2); return v; }
function render(){
  const t=$("#tbl");
  const shown=rows.filter(r=>filter==="all"||r.state===filter);
  if(!shown.length){ t.innerHTML=""; $("#empty").textContent=
     curDate? "0 candidates on "+curDate : "No scans yet — click Run scan."; return; }
  $("#empty").textContent="";
  let h="<tr>"+COLS.map(c=>`<th title="${esc(c[1])}">${esc(c[0])}</th>`).join("")+"</tr>";
  for(const r of shown){
    const cls=r.state==="TRIGGERED"?"trig":"coil";
    h+=`<tr class="${cls}">`+COLS.map(c=>{
      const k=c[0], v=r[k];
      if(k==="symbol"){ const sym=safeSym(r.symbol);
        return `<td class="sym"><a href="#" data-sym="${esc(sym)}">${esc(sym)}</a></td>`; }
      if(k==="state")return `<td><span class="pill ${cls}">${esc(v)}</span></td>`;
      return `<td>${esc(fmt(v))}</td>`;
    }).join("")+"</tr>";
  }
  t.innerHTML=h;
  t.querySelectorAll("a[data-sym]").forEach(a=>a.onclick=e=>{
    e.preventDefault(); openChart(a.dataset.sym); });
}
function openChart(sym){
  sym=safeSym(sym); if(!sym)return;
  const s=encodeURIComponent(sym), d=encodeURIComponent(curDate);
  $("#mtitle").textContent=sym+" — "+curDate;
  $("#mimg").src=`/api/chart/${d}/${s}`;
  $("#mtv").href=`https://in.tradingview.com/chart/?symbol=NSE%3A${s}`;
  $("#msc").href=`https://www.screener.in/company/${s}/consolidated/`;
  $("#modal").style.display="flex";
}
$("#mclose").onclick=e=>{e.preventDefault();$("#modal").style.display="none";};
$("#modal").onclick=e=>{if(e.target.id==="modal")$("#modal").style.display="none";};
document.addEventListener("keydown",e=>{if(e.key==="Escape")$("#modal").style.display="none";});
for(const b of document.querySelectorAll("#filters button"))
  b.onclick=()=>{filter=b.dataset.f;
    document.querySelectorAll("#filters button").forEach(x=>x.classList.remove("sel"));
    b.classList.add("sel"); render();};
async function loadDates(){
  const ds=await (await fetch("/api/dates")).json();
  const bar=$("#dateBar"); bar.innerHTML="";
  ds.forEach((d,i)=>{ const b=document.createElement("button"); b.textContent=d;
    if(i===0)b.classList.add("sel"); b.onclick=()=>selDate(d,b); bar.appendChild(b); });
  if(ds.length)selDate(ds[0], bar.firstChild); else render();
}
async function selDate(d,btn){
  curDate=d; document.querySelectorAll("#dateBar button").forEach(x=>x.classList.remove("sel"));
  if(btn)btn.classList.add("sel");
  rows=await (await fetch("/api/results/"+encodeURIComponent(d))).json(); render();
}
let VIEWER_ONLY=false, _running=false;
// Continuous, error-TOLERANT polling: a dropped request (free dyno busy mid-scan)
// must never freeze the UI — we always reschedule, and always reflect true state.
async function poll(){
  try{
    const j=await (await fetch("/api/status")).json();
    $("#msg").textContent=j.message||"";
    const pct=j.total?Math.round(100*j.done/j.total):(j.running?5:0);
    $("#bar").style.display=j.running?"block":"none";
    $("#barfill").style.width=pct+"%";
    if(!VIEWER_ONLY){
      $("#run").disabled=j.running; $("#uni").disabled=j.running;
      $("#run").textContent=j.running?"Scanning…":"Run scan";
    }
    if(_running && !j.running) loadDates();   // scan just finished -> refresh dates
    _running=j.running;
  }catch(e){ /* transient hiccup — keep polling, don't freeze */ }
  setTimeout(poll,1500);
}
$("#run").onclick=async()=>{
  const uni=$("#uni").value;
  $("#run").disabled=true; $("#run").textContent="Scanning…";   // instant feedback
  try{
    const r=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({universe:uni})});
    if(r.status===409){$("#msg").textContent="A scan is already running.";}
    else if(r.status===403){$("#msg").textContent="Read-only deployment — scans run locally.";}
  }catch(e){ $("#msg").textContent="Couldn't start scan (server busy) — try again."; }
};
async function applyConfig(){
  try{ VIEWER_ONLY=!!(await (await fetch("/api/config")).json()).viewer_only; }
  catch(e){ VIEWER_ONLY=false; }
  if(VIEWER_ONLY){
    $("#run").style.display="none"; $("#uni").style.display="none";
    const n=document.createElement("span");
    n.style.cssText="color:var(--mut);font-size:12px";
    n.textContent="Read-only — scans run locally & sync via the database";
    document.querySelector("header").appendChild(n);
  }
}
(async()=>{ await applyConfig(); loadDates(); poll(); })();
</script></body></html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5058)
    a = ap.parse_args()
    app.run(host=a.host, port=a.port, debug=False, threaded=True)
