"""
Visual dashboard for the LangGraph fish auction.

Runs the auction of auction_langgraph.py step by step and shows it in the
browser: the fish on sale with its picture, the price, a countdown until the
next price drop, and every merchant with its budget, stock, decision and the
reason given by the LLM (or the rules).

    python dashboard.py                # then open http://localhost:8000
    python dashboard.py --port 8080

Only uses the Python standard library plus the project's own files.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

from auction_langgraph import Simulation
from auction_osbrain import DEFAULT_MODELS, merchant_results, parse_common

LOCK = threading.Lock()
STATE = {"status": "idle"}


def reset_state(config, sim):
    merchants = {}
    for name, m in sim.initial_state()["merchants"].items():
        merchants[name] = {
            "id": m["merchant_id"], "personality": m["personality"],
            "preference": m["preference"], "budget0": m["budget0"],
            "budget": m["budget"], "stock": dict(m["stock"]),
            "status": "idle", "action": "", "reason": "", "source": "",
        }
    return {
        "status": "running", "config": config, "round": 0,
        "product": None, "price": None, "deadline": None, "tick": config["tick"],
        "merchants": merchants, "log": [], "message": "Preparing the auction…",
        "remaining": len(sim.catalog), "total": len(sim.catalog), "results": [],
        "lots": [{"id": p["product_id"], "op": p["operator_id"], "type": p["product_type"],
                  "start": p["start_price"], "status": "pending", "buyer": "", "price": None}
                 for p in sim.catalog],
    }


def lot(product_id):
    return next(x for x in STATE["lots"] if x["id"] == product_id)


def wait(seconds, product_id):
    """Sleep, but return at once if the user asked to skip this fish."""
    end = time.time() + seconds
    while time.time() < end:
        if STATE.get("skip") == product_id:
            return
        time.sleep(0.05)


def run_auction(config):
    args = SimpleNamespace(
        operators=config["operators"], merchants=config["merchants"],
        fish_min=config["fish_min"], fish_max=config["fish_max"],
        budgets=config["budgets"], personalities="cautious,greedy,preference",
        strategy=config["strategy"], provider=config["provider"], model=None,
        seed=config["seed"],
    )
    _, catalog, profiles, model, _ = parse_common(args)
    sim = Simulation(catalog, profiles, args.strategy, args.provider, model,
                     args.seed, args.operators)
    tick = config["tick"]
    with LOCK:
        STATE.clear()
        STATE.update(reset_state(config, sim))
        STATE["config"]["model"] = model if args.strategy != "rules" else "rules"

    round_start = time.time()
    final_merchants = {}
    try:
        for update in sim.app.stream(sim.initial_state(), sim.config, stream_mode="updates"):
            for node, data in update.items():
                data = data or {}
                if node.startswith("operator_"):
                    round_start = time.time()
                    auction = data["auction"]
                    with LOCK:
                        new_fish = STATE["product"] is None or \
                            STATE["product"]["product_id"] != auction["product_id"]
                        STATE["product"] = {k: auction[k] for k in (
                            "product_id", "operator_id", "product_type",
                            "start_price", "bottom_price", "decrement")}
                        STATE["price"] = auction["price"]
                        STATE["round"] = auction["rounds"]
                        skipping = STATE.get("skip") == auction["product_id"]
                        STATE["deadline"] = None if skipping else round_start + tick
                        if new_fish:
                            STATE["remaining"] -= 1
                            lot(auction["product_id"])["status"] = "live"
                        STATE["message"] = (f"Operator {auction['operator_id']} offers fish "
                                            f"{auction['product_id']} at {auction['price']} €")
                        for m in STATE["merchants"].values():
                            m.update(status="thinking", action="", reason="", source="")
                elif node.startswith("decide_"):
                    name = node.removeprefix("decide_")
                    d = data["decisions"][0]
                    with LOCK:
                        STATE["merchants"][name].update(
                            status="buy" if d["Action"] == "BUY" else "wait",
                            action=d["Action"], reason=d["Reason"], source=d["Source"])
                elif node.startswith("resolve_"):
                    outcome = data["outcome"]
                    if outcome["msg"] == "ACTIVE":
                        # keep the round on screen until the countdown ends
                        wait(max(0.0, tick - (time.time() - round_start)),
                             STATE["product"]["product_id"])
                        continue
                    row = data["log"][0]
                    with LOCK:
                        STATE["log"].insert(0, row)
                        closed = lot(int(row["Product"]))
                        closed["status"] = "sold" if outcome["msg"] == "SOLD" else "out"
                        closed["buyer"] = row["Merchant"]
                        closed["price"] = row["Sale Price"] if outcome["msg"] == "SOLD" else None
                        STATE["deadline"] = None
                        if outcome["msg"] == "SOLD":
                            winner = outcome["merchant_id"]
                            STATE["merchants"][winner]["status"] = "won"
                            for name, m in STATE["merchants"].items():
                                if name != winner and m["status"] == "buy":
                                    m["status"] = "lost"
                            STATE["message"] = (f"Sold: fish {row['Product']} goes to "
                                                f"merchant {row['Merchant']} for {row['Sale Price']} €")
                        else:
                            STATE["message"] = (f"Fish {row['Product']} discarded: nobody "
                                                f"bought it before the bottom price")
                        STATE["sold"] = outcome["msg"]
                        STATE["skip"] = None
                elif node.startswith("settle_"):
                    if "merchants" in data:
                        for name, m in data["merchants"].items():
                            final_merchants[name] = m
                            with LOCK:
                                STATE["merchants"][name].update(
                                    budget=m["budget"], stock=dict(m["stock"]))
                elif node == "evaluator":
                    if data.get("finished"):
                        break
                    if STATE.get("sold"):
                        time.sleep(max(1.5, min(4.0, tick * 0.6)))  # let people see the sale
                        with LOCK:
                            STATE["sold"] = None
                            for m in STATE["merchants"].values():
                                m.update(status="idle", action="", reason="")
        with LOCK:
            initial = sim.initial_state()["merchants"]
            STATE["results"] = [merchant_results({**initial[n], **final_merchants.get(n, {})})
                                for n in initial]
            STATE.update(status="finished", deadline=None,
                         message="Auction finished")
    except Exception as error:  # show it in the page instead of dying silently
        with LOCK:
            STATE.update(status="error", message=f"Error: {error}")
        raise


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, content_type="application/json", code=200):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send(PAGE, "text/html; charset=utf-8")
        elif path == "/state":
            with LOCK:
                body = json.dumps({**STATE, "now": time.time()})
            self.send(body)
        else:
            self.send("{}", code=404)

    def do_POST(self):
        if urlparse(self.path).path == "/skip":
            with LOCK:
                if STATE.get("status") != "running" or not STATE.get("product") or STATE.get("sold"):
                    self.send(json.dumps({"error": "There is no fish on sale"}), code=409)
                    return
                STATE["skip"] = STATE["product"]["product_id"]
                STATE["deadline"] = None
                STATE["message"] = f"Skipping fish {STATE['skip']}: resolved without waiting"
            self.send(json.dumps({"ok": True}))
            return
        if urlparse(self.path).path != "/start":
            self.send("{}", code=404)
            return
        with LOCK:
            if STATE.get("status") == "running":
                self.send(json.dumps({"error": "An auction is already running"}), code=409)
                return
            STATE["status"] = "running"
        q = parse_qs(urlparse(self.path).query)
        get = lambda k, d: q.get(k, [d])[0]
        strategy = get("strategy", "rules")
        config = {
            "strategy": strategy if strategy in ("llm", "hybrid") else "rules",
            "provider": get("provider", "anthropic"),
            "seed": int(get("seed", "1")),
            "tick": float(get("tick", "7")),
            "operators": int(get("operators", "2")),
            "merchants": int(get("merchants", "3")),
            "fish_min": int(get("fish_min", "3")),
            "fish_max": int(get("fish_max", "4")),
            "budgets": get("budgets", "100"),
        }
        if config["provider"] not in DEFAULT_MODELS:
            config["provider"] = "anthropic"
        threading.Thread(target=run_auction, args=(config,), daemon=True).start()
        self.send(json.dumps({"ok": True}))


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Dutch fish auction</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:#EBF0F4; --panel:#F6F9FB; --card:#FFFFFF; --ink:#1C2730; --steel:#3D4963; --mute:#6B7A89;
    --line:#D2DBE3; --navy:#0C3B5D; --blue:#328BC3; --gold:#D9B312; --sold:#2E8B57; --signal:#D2453A;
    --head:#0C3B5D; --head-ink:#FFFFFF; --head-mute:#A9C4D8; --field:#13496F; --field-line:#2A6390;
    --lamp-off:#D2DBE3; --lamp-past:#8DB8D6; --fish-body:#DDEAF3; --fish-line:#0C3B5D; --fish-fin:#328BC3;
    --won-bg:#E4F2EA; --tag-wait:#E6EBF0;
    --num:"Barlow Condensed", "Arial Narrow", system-ui, sans-serif;
    --txt:"Barlow", system-ui, -apple-system, sans-serif;
    color-scheme: light;
  }
  [data-theme="dark"] {
    --bg:#151D24; --panel:#1B252E; --card:#242F38; --ink:#E7EEF4; --steel:#B3C2D1; --mute:#8291A0;
    --line:#34414E; --head:#0A2840; --head-ink:#FFFFFF; --head-mute:#88A9C2; --field:#0F3553; --field-line:#24577F;
    --lamp-off:#34414E; --lamp-past:#2C6E9C; --fish-body:#2B4A63; --fish-line:#CFE2F0; --fish-fin:#328BC3;
    --won-bg:#1E3A2D; --tag-wait:#2F3B47; --sold:#4CB37E; --signal:#E2675C;
    color-scheme: dark;
  }
  * { box-sizing:border-box; }
  html, body { margin:0; background:var(--bg); color:var(--ink); font-family:var(--txt); font-size:15px; line-height:1.45; }
  body { transition:background .25s, color .25s; }
  button, input, select { font:inherit; color:inherit; }
  :focus-visible { outline:2px solid var(--gold); outline-offset:2px; }

  .bar { display:flex; align-items:flex-end; gap:22px; padding:16px 32px; background:var(--head); color:var(--head-ink); flex-wrap:wrap; }
  .brand { margin-right:auto; }
  .brand b { font-family:var(--num); font-size:28px; font-weight:700; display:block; line-height:1; }
  .brand span { color:var(--head-mute); font-size:13px; }
  .field { display:flex; flex-direction:column; gap:4px; font-size:12px; color:var(--head-mute); }
  .field input, .field select { width:92px; padding:6px 8px; background:var(--field); border:1px solid var(--field-line); border-radius:6px; color:#fff; }
  .field select { width:170px; }
  .field select option { color:#1C2730; background:#fff; }
  .field input:disabled, .field select:disabled { opacity:.6; }
  .btn { padding:8px 18px; border-radius:6px; border:1px solid var(--gold); background:var(--gold); color:#1C2730; font-weight:600; cursor:pointer; }
  .btn:disabled { opacity:.4; cursor:not-allowed; }
  .theme { background:transparent; border:1px solid var(--field-line); color:var(--head-ink); padding:8px 12px; border-radius:6px; cursor:pointer; display:flex; gap:8px; align-items:center; }
  .theme svg { width:16px; height:16px; }
  .progress { height:4px; background:var(--field); }
  .progress i { display:block; height:100%; width:0; background:var(--gold); transition:width .5s; }

  main { display:grid; grid-template-columns:minmax(380px, 470px) 1fr; min-height:calc(100vh - 84px); }
  .clock { border-right:1px solid var(--line); background:var(--panel); }
  .clock-inner { position:sticky; top:0; padding:28px 32px; display:flex; flex-direction:column; align-items:center; }
  .dial { position:relative; width:390px; max-width:100%; aspect-ratio:1; }
  .dial svg { width:100%; height:100%; display:block; }
  .lamp { fill:var(--lamp-off); transition:fill .25s; }
  .lamp.past { fill:var(--lamp-past); } .lamp.now { fill:var(--gold); stroke:var(--panel); stroke-width:3; }
  .ring { stroke:var(--line); } .tick-label { fill:var(--mute); }
  #timer { stroke:var(--blue); }
  .readout { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }
  .price { font-family:var(--num); font-weight:700; font-size:96px; line-height:.9; font-variant-numeric:tabular-nums; }
  .price small { font-size:40px; font-weight:600; margin-left:2px; color:var(--blue); }
  .price.sold, .price.sold small { color:var(--sold); }
  .price.discarded { color:var(--mute); text-decoration:line-through; text-decoration-thickness:4px; }
  .below { font-size:13px; color:var(--mute); margin-top:6px; font-variant-numeric:tabular-nums; }
  .state { margin-top:10px; font-family:var(--num); font-size:22px; font-weight:600; min-height:28px; }
  .state.sold { color:var(--sold); } .state.discarded { color:var(--signal); } .state.skip { color:var(--gold); }

  .lot { width:100%; margin-top:18px; display:grid; grid-template-columns:120px 1fr; gap:16px; align-items:center; border-top:1px solid var(--line); padding-top:18px; }
  .lot svg { width:120px; }
  .lot h2 { font-family:var(--num); font-size:28px; margin:0; line-height:1; }
  .lot p { margin:4px 0 0; color:var(--steel); font-size:13px; }
  .actions { width:100%; display:flex; gap:10px; margin-top:18px; }
  .skipbtn { flex:1; padding:9px 16px; border-radius:6px; border:1.5px solid var(--blue); background:transparent; color:var(--blue); font-weight:600; cursor:pointer; }
  .skipbtn:hover:not(:disabled) { background:var(--blue); color:#fff; }
  .skipbtn:disabled { opacity:.35; cursor:not-allowed; }
  .note { width:100%; margin-top:14px; font-size:13px; color:var(--steel); min-height:40px; }

  .right { padding:28px 32px; display:flex; flex-direction:column; gap:30px; }
  h3 { font-family:var(--num); font-weight:600; font-size:21px; margin:0 0 12px; }
  .buyers { display:flex; flex-direction:column; gap:10px; }
  .buyer { --c:var(--blue); display:grid; grid-template-columns:48px 170px 150px 160px 1fr; gap:18px; padding:14px 18px 14px 14px; background:var(--card); border-radius:10px; border-left:6px solid var(--c); align-items:center; transition:background .3s; }
  .avatar { width:44px; height:44px; border-radius:50%; background:var(--c); color:#fff; display:grid; place-items:center; font-family:var(--num); font-weight:700; font-size:22px; }
  .buyer .who b { font-family:var(--num); font-size:20px; display:block; line-height:1.1; }
  .buyer .who span { font-size:12px; color:var(--mute); }
  .money { font-variant-numeric:tabular-nums; font-size:14px; }
  .money b { font-family:var(--num); font-size:20px; }
  .money span { color:var(--mute); font-size:12px; }
  .meter { height:6px; background:var(--line); margin-top:6px; border-radius:3px; overflow:hidden; }
  .meter i { display:block; height:100%; background:var(--c); transition:width .4s; }
  .stock { display:flex; gap:12px; }
  .stock div { text-align:center; font-size:12px; color:var(--mute); min-width:42px; }
  .stock div b { display:block; font-family:var(--num); font-size:22px; color:var(--ink); line-height:1.1; }
  .stock div.fav { color:var(--ink); font-weight:600; }
  .stock div.fav b { color:var(--c); }
  .stock div.fav::after { content:"favourite"; display:block; font-size:10px; font-weight:500; color:var(--c); }
  .decision { font-size:13px; align-self:start; }
  .tag { display:inline-block; font-family:var(--num); font-weight:600; font-size:15px; padding:1px 10px; border-radius:999px; background:var(--tag-wait); color:var(--steel); }
  .tag.buy { background:var(--gold); color:#1C2730; } .tag.won { background:var(--sold); color:#fff; }
  .tag.thinking { background:transparent; color:var(--blue); padding-left:0; }
  .tag.lost { text-decoration:line-through; } .tag.veto { background:var(--signal); color:#fff; }
  .decision q { display:block; color:var(--steel); margin-top:5px; quotes:"“" "”"; }
  .buyer.won { background:var(--won-bg); }

  .ledger { display:grid; grid-template-columns:minmax(0, 3fr) minmax(0, 2fr); gap:32px; align-items:start; }
  .board { display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:16px; }
  .board > div { background:var(--card); border-radius:10px; padding:12px 14px; }
  .board h4 { margin:0 0 6px; font-size:13px; font-weight:600; color:var(--steel); }
  .lotrow { display:grid; grid-template-columns:24px 1fr auto; gap:8px; align-items:center; padding:7px 0; border-bottom:1px solid var(--line); font-size:13px; font-variant-numeric:tabular-nums; }
  .lotrow:last-child { border-bottom:0; }
  .lotrow b { font-family:var(--num); font-size:16px; }
  .lotrow.pending, .lotrow.out { color:var(--mute); }
  .lotrow.live b, .lotrow.live .what { color:var(--gold); font-weight:600; }
  .chip { display:inline-flex; align-items:center; gap:6px; }
  .dot { width:10px; height:10px; border-radius:50%; background:var(--c); display:inline-block; }
  .results { background:var(--card); border-radius:10px; padding:6px 14px; }
  table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
  th { text-align:left; font-weight:600; color:var(--steel); border-bottom:1px solid var(--line); padding:8px 4px; }
  td { border-bottom:1px solid var(--line); padding:8px 4px; }
  tr:last-child td { border-bottom:0; }
  td.num, th.num { text-align:right; }
  tr.best td { font-weight:700; } tr.best td.num b { color:var(--sold); }
  .empty { color:var(--mute); font-size:13px; padding:10px 4px; }
  @media (max-width: 1150px) { main { grid-template-columns:1fr; } .clock { border-right:0; border-bottom:1px solid var(--line); } .buyer { grid-template-columns:48px 1fr 1fr; } .ledger { grid-template-columns:1fr; } }
  @media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
</style></head>
<body>
<header class="bar">
  <div class="brand"><b>Fish auction</b><span>Dutch auction with LangGraph agents</span></div>
  <label class="field">Strategy<select id="strategy">
    <option value="llm">LLM (Claude)</option><option value="hybrid">Hybrid: LLM with veto</option><option value="rules">Rules</option></select></label>
  <label class="field">Seed<input id="seed" type="number" value="1"></label>
  <label class="field">Seconds per drop<input id="tick" type="number" value="5" step="0.5" min="0.5"></label>
  <label class="field">Fish per operator<input id="fish" type="number" value="3" min="1" max="10"></label>
  <label class="field">Merchants<input id="nmerch" type="number" value="3" min="1" max="6"></label>
  <button class="btn" id="start">Start auction</button>
  <button class="theme" id="theme" type="button" aria-label="Switch between light and dark mode"></button>
</header>
<div class="progress" aria-hidden="true"><i id="progress"></i></div>

<main>
  <section class="clock" aria-label="Auction clock"><div class="clock-inner">
    <div class="dial">
      <svg viewBox="0 0 360 360" id="dialsvg" role="img" aria-label="Current price on the clock"></svg>
      <div class="readout">
        <div class="price" id="price">–</div>
        <div class="below" id="below">Press “Start auction”</div>
        <div class="state" id="state"></div>
      </div>
    </div>
    <div class="lot">
      <div id="fishimg"></div>
      <div><h2 id="fname">No fish on sale</h2><p id="fsub">Operators take turns, one fish at a time.</p></div>
    </div>
    <div class="actions">
      <button class="skipbtn" id="skip" disabled title="Resolves the current fish without waiting between price drops">Skip this fish</button>
    </div>
    <div class="note" id="msg" aria-live="polite"></div>
  </div></section>

  <section class="right">
    <div>
      <h3>Merchants</h3>
      <div class="buyers" id="buyers"><div class="empty">Shown when the auction starts.</div></div>
    </div>
    <div class="ledger">
      <div><h3>Lots by operator</h3><div class="board" id="board"><div class="empty">Shown when the auction starts.</div></div></div>
      <div><h3>Results</h3><div class="results" id="results"><div class="empty">Shown at the end.</div></div></div>
    </div>
  </section>
</main>

<script>
const FISH = {
  H: { name:"Hake", body:"M18 60 Q70 34 150 40 Q215 44 248 60 Q215 76 150 80 Q70 86 18 60 Z", tail:"M248 60 L286 36 L278 60 L286 84 Z" },
  S: { name:"Sole", body:"M28 60 Q60 20 150 18 Q228 22 254 60 Q228 98 150 102 Q60 100 28 60 Z", tail:"M254 60 L286 44 L281 60 L286 76 Z" },
  T: { name:"Tuna", body:"M14 60 Q60 24 140 26 Q214 30 244 60 Q214 90 140 94 Q60 96 14 60 Z", tail:"M244 60 L290 20 L270 60 L290 100 Z" },
};
const NAMES = { H:"hake", S:"sole", T:"tuna" };
const PERS = { cautious:"cautious", greedy:"greedy", preference:"preference-driven" };
const STATUS = { thinking:["thinking","Thinking"], buy:["buy","Wants to buy"], wait:["wait","Waits"],
                 won:["won","Bought"], lost:["lost","Missed out"], idle:["wait",""] };
const $ = id => document.getElementById(id);
// one colour per buyer, from the blue/gold palette plus four that stay apart from it
const BUYER = ["#328BC3", "#D9B312", "#2FA39A", "#C2507A", "#7B6CC4", "#E07B39"];
const col = id => BUYER[(Number(id) - 1) % BUYER.length];
const SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
const MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem("auction-theme", t);
  $("theme").innerHTML = t === "dark" ? SUN + "Light mode" : MOON + "Dark mode";
}
setTheme(localStorage.getItem("auction-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
const esc = t => String(t ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

function fishSVG(t, w) {
  const f = FISH[t];
  return `<svg viewBox="0 0 300 120" ${w ? `width="${w}"` : ""} aria-hidden="true">
    <path d="${f.tail}" style="fill:var(--fish-fin)"/><path d="${f.body}" style="fill:var(--fish-body);stroke:var(--fish-line)" stroke-width="3"/>
    <path d="M70 46 Q80 60 70 74" style="stroke:var(--fish-line)" stroke-width="2.5" fill="none"/>
    ${t === "T" ? '<path d="M120 30 L140 8 L160 31 Z M130 92 L142 108 L154 92 Z" style="fill:var(--fish-fin)"/>' : ''}
    ${t === "S" ? '<circle cx="120" cy="48" r="4" style="fill:var(--fish-fin)"/><circle cx="170" cy="70" r="5" style="fill:var(--fish-fin)"/><circle cx="200" cy="46" r="3" style="fill:var(--fish-fin)"/>' : ''}
    <circle cx="44" cy="55" r="5" style="fill:var(--fish-line)"/></svg>`;
}

// ---- Auction clock: one lamp per price step, lit from start price downwards ----
const CX = 180, CY = 180, R = 140, A0 = -225, A1 = 45; // 270° arc
function polar(r, deg) { const a = deg * Math.PI / 180; return [CX + r * Math.cos(a), CY + r * Math.sin(a)]; }
function arcPath(r, d0, d1) { const [x0,y0] = polar(r,d0), [x1,y1] = polar(r,d1); return `M${x0} ${y0} A${r} ${r} 0 ${d1-d0>180?1:0} 1 ${x1} ${y1}`; }
let dialKey = null;
function drawDial(p, price, left, tick) {
  const svg = $("dialsvg");
  const steps = p ? Math.max(1, Math.ceil((p.start_price - p.bottom_price) / p.decrement)) + 1 : 12;
  const key = p ? `${p.product_id}-${steps}` : "none";
  if (key !== dialKey) {
    let h = `<path d="${arcPath(R+11, A0, A1)}" class="ring" stroke-width="1" fill="none"/>`;
    for (let i = 0; i < steps; i++) {
      const d = A0 + (A1 - A0) * (steps === 1 ? 0 : i / (steps - 1)), [x, y] = polar(R, d);
      h += `<circle class="lamp" id="lamp${i}" cx="${x}" cy="${y}" r="7"/>`;
      if (p) { const [tx, ty] = polar(R + 24, d), v = Math.max(p.bottom_price, p.start_price - i * p.decrement);
        h += `<text x="${tx}" y="${ty + 4}" font-size="11" class="tick-label" text-anchor="middle" font-family="Barlow">${v}</text>`; }
    }
    h += `<path id="timer" d="${arcPath(R-22, A0, A1)}" stroke-width="3" fill="none" stroke-linecap="round"/>`;
    svg.innerHTML = h; dialKey = key;
  }
  const idx = p && price != null ? Math.min(steps - 1, Math.round((p.start_price - price) / p.decrement)) : -1;
  for (let i = 0; i < steps; i++) {
    const el = document.getElementById("lamp" + i);
    if (el) el.setAttribute("class", "lamp" + (i < idx ? " past" : i === idx ? " now" : ""));
  }
  const timer = document.getElementById("timer");
  if (timer) {
    const len = timer.getTotalLength(), frac = left == null ? 0 : Math.max(0, Math.min(1, left / tick));
    timer.style.strokeDasharray = `${len}`; timer.style.strokeDashoffset = `${len * (1 - frac)}`;
  }
}

async function post(path) {
  try {
    const r = await fetch(path, { method:"POST" });
    if (!r.ok) $("msg").textContent = (await r.json()).error || "The action could not be completed.";
  } catch (e) { $("msg").textContent = "Cannot reach the server. Is dashboard.py still running?"; }
}
$("start").addEventListener("click", () => post("/start?" + new URLSearchParams({
  strategy:$("strategy").value, seed:$("seed").value, tick:$("tick").value,
  fish_min:$("fish").value, fish_max:$("fish").value, merchants:$("nmerch").value })));
$("skip").addEventListener("click", () => post("/skip"));

let S = null, synced = false;
function render(s) {
  const running = s.status === "running";
  $("start").disabled = running;
  if (s.config && !synced) {  // show the settings of the auction already on screen
    synced = true;
    $("strategy").value = s.config.strategy; $("seed").value = s.config.seed; $("tick").value = s.config.tick;
    $("fish").value = s.config.fish_min; $("nmerch").value = s.config.merchants;
  }
  for (const id of ["strategy", "seed", "tick", "fish", "nmerch"]) $(id).disabled = running;
  $("skip").disabled = !(running && s.product && !s.sold && s.skip !== s.product.product_id);
  $("msg").textContent = s.message || "";
  const p = s.product;
  if (p) {
    $("price").innerHTML = `${s.price}<small>€</small>`;
    $("price").className = "price" + (s.sold === "SOLD" ? " sold" : s.sold === "DISCARDED" ? " discarded" : "");
    $("below").dataset.base = `started at ${p.start_price} €, bottom ${p.bottom_price} €`;
    $("fishimg").innerHTML = fishSVG(p.product_type);
    $("fname").textContent = `${FISH[p.product_type].name}, fish ${p.product_id}`;
    $("fsub").textContent = `Sold by operator ${p.operator_id}. ${s.remaining} of ${s.total} fish left.`;
  }
  const st = $("state");
  if (s.status === "finished") { st.className = "state"; st.textContent = "Auction finished"; }
  else if (s.sold === "SOLD") { st.className = "state sold"; st.textContent = "Sold"; }
  else if (s.sold === "DISCARDED") { st.className = "state discarded"; st.textContent = "Discarded"; }
  else if (p && s.skip === p.product_id) { st.className = "state skip"; st.textContent = "Skipping…"; }
  else { st.className = "state"; st.textContent = ""; }

  const ms = Object.values(s.merchants || {});
  if (ms.length) $("buyers").innerHTML = ms.map(m => {
    let [cls, label] = STATUS[m.status] || ["wait", ""];
    if (m.source === "veto") { cls = "veto"; label = "Vetoed"; }
    if (m.status === "thinking") label = "Thinking…";
    const reason = m.status === "thinking" ? "" : m.reason;
    const rowCls = m.status === "won" ? "won" : m.status === "buy" && cls !== "veto" ? "buy" : "";
    return `<div class="buyer ${rowCls}" style="--c:${col(m.id)}">
      <div class="avatar" aria-hidden="true">${m.id}</div>
      <div class="who"><b>Merchant ${m.id}</b><span>${PERS[m.personality]}</span></div>
      <div class="money"><b>${m.budget} €</b> <span>of ${m.budget0} €</span><div class="meter"><i style="width:${Math.max(0, m.budget / m.budget0 * 100)}%"></i></div></div>
      <div class="stock">${["H","S","T"].map(t => `<div class="${t === m.preference ? "fav" : ""}"><b>${m.stock[t]}</b>${NAMES[t]}</div>`).join("")}</div>
      <div class="decision">${label ? `<span class="tag ${cls}">${label}</span>` : ""}${reason ? `<q>${esc(reason)}</q>` : ""}</div>
    </div>`; }).join("");

  const lots = s.lots || [];
  const done = lots.filter(l => l.status === "sold" || l.status === "out").length;
  $("progress").style.width = lots.length ? `${done / lots.length * 100}%` : "0";
  if (lots.length) {
    const ops = [...new Set(lots.map(l => l.op))];
    $("board").innerHTML = ops.map(op => `<div><h4>Operator ${op}</h4>` + lots.filter(l => l.op === op).map(l => {
      const out = l.status === "sold" ? `Merchant ${l.buyer}, ${l.price} €` : l.status === "out" ? "Discarded"
                : l.status === "live" ? "On sale" : `starts at ${l.start} €`;
      return `<div class="lotrow ${l.status}"><b>${l.id}</b><span>${NAMES[l.type]}</span><span class="what">${l.status === "sold" ? `<span class="chip" style="--c:${col(l.buyer)}"><i class="dot"></i>${out}</span>` : out}</span></div>`;
    }).join("") + `</div>`).join("");
  }

  if (s.results && s.results.length) {
    $("results").innerHTML = `<table><thead><tr><th>Merchant</th><th class="num">Hake</th><th class="num">Sole</th><th class="num">Tuna</th><th class="num">Spent</th><th class="num">Score</th></tr></thead><tbody>` +
      s.results.map(r => `<tr class="${r.Score === Math.max(...s.results.map(x => x.Score)) ? "best" : ""}"><td><span class="chip" style="--c:${col(r.Merchant)}"><i class="dot"></i>Merchant ${r.Merchant}${r.Complete ? " (complete)" : ""}</span></td><td class="num">${r.H}</td><td class="num">${r.S}</td><td class="num">${r.T}</td><td class="num">${r.Spent} €</td><td class="num"><b>${r.Score}</b></td></tr>`).join("") + `</tbody></table>`;
  } else if (running) $("results").innerHTML = `<div class="empty">Shown at the end.</div>`;
}

function frame() {
  if (S) {
    let left = null;
    if (S.deadline) left = Math.max(0, S.deadline - (S.now + (Date.now() - S.fetched) / 1000));
    drawDial(S.product, S.price, left, S.tick);
    const b = $("below");
    if (S.product && b.dataset.base) b.textContent = b.dataset.base + (left != null && !S.sold ? `, ${S.price <= S.product.bottom_price ? "closes" : "drops"} in ${Math.ceil(left)} s` : "");
  } else drawDial(null, null, null, 1);
  requestAnimationFrame(frame);
}
async function poll() {
  try { const s = await (await fetch("/state")).json(); s.fetched = Date.now(); S = s; render(s); }
  catch (e) { $("msg").textContent = "Lost connection to the server."; }
  setTimeout(poll, 300);
}
poll(); frame();
</script>
</body></html>
"""



def main():
    parser = argparse.ArgumentParser(description="Web dashboard for the fish auction")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://localhost:{args.port} in your browser (Ctrl+C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
