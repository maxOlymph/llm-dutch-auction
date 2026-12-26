"""
Dutch fish auction with osBrain (asynchronous message passing).

Rule-based mode: Operators publish fish through PUB/SUB and the price falls
until a Merchant answers with a BUY message (PUSH/PULL). Merchants decide with
hand-written rules that depend on their personality.

LLM mode: the same Merchants keep their reactive layer (messages,
budget, stock), but the BUY/WAIT decision is delegated to a Large Language
Model that answers in strict JSON. The reactive layer still enforces the hard
constraints (never spend more than the available budget).

Examples:
    python auction_osbrain.py --strategy rules
    python auction_osbrain.py --strategy llm --provider anthropic
    python auction_osbrain.py --strategy llm --provider groq
    python auction_osbrain.py --strategy hybrid    (LLM proposes, the rules veto)
    python auction_osbrain.py --operators 3 --merchants 5 --fish-min 4 --fish-max 8 --seed 7

After every run the program writes, inside --outdir:
    setup_<date>.csv      merchants and their configuration
    log_<date>.csv        every product: type, sale price and buyer (empty if unsold)
    results_<date>.csv    per-merchant outcome (stock, money spent, score)
    decisions_<date>.csv  every BUY/WAIT decision with its reason (rules or LLM)
"""

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

FISH_TYPES = ["H", "S", "T"]
FISH_NAMES = {"H": "hake", "S": "sole", "T": "tuna"}
# Reference (start price, bottom price) for each type of fish.
FISH_PRICES = {"H": (40, 10), "S": (60, 15), "T": (80, 20)}
PERSONALITIES = ["cautious", "greedy", "preference"]

PERSONALITY_PROMPTS = {
    "cautious": "You are CAUTIOUS: you only buy when the price is low compared "
                "with the starting price, and you protect your budget.",
    "greedy": "You are GREEDY: you buy quickly, even at fairly high prices, to "
              "beat the other merchants before they take the fish.",
    "preference": "You are PREFERENCE-DRIVEN: you prioritise your favourite fish "
                  "and accept to pay more for it, while you are patient with "
                  "the other types.",
}

SYSTEM_PROMPT = """You are merchant {merchant_id} in a Dutch fish auction (la subhasta del peix).
Each fish starts at a high price that decreases step by step until someone buys it.
The first merchant who says BUY gets the fish at the current price. If nobody buys
before the bottom price, the fish is discarded. You never know the bottom price.
There are three types of fish: H (hake), S (sole) and T (tuna).

Your goals, in order:
1. Obtain at least one fish of each type (H, S and T).
2. Obtain as many fish of your favourite type ({preference}) as possible.
3. Never spend more money than you have: your balance can never be negative.

{personality}

Answer only with a JSON object with the keys "action" ("BUY" or "WAIT") and
"reason" (one short sentence)."""

USER_PROMPT = """New offer from operator {operator_id}.
Fish: product {product_id}, type {product_type} ({fish_name}).
Current price: {price}. Starting price of this fish: {start_price} (now {ratio:.0%} of it).
Your favourite type: {preference}. This fish is {fav_text}.
Your available budget: {available} (initial budget {budget0}).
Your stock: H={H}, S={S}, T={T}. Types you still need: {missing}.
Money you should keep for the other missing types (estimate): {reserve}.
Fish already sold in this auction: {sold_count}. Average prices you have seen sold: {seen}.
Do you BUY this fish now at {price}, or WAIT for a lower price?"""

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["BUY", "WAIT"]},
        "reason": {"type": "string"},
    },
    "required": ["action", "reason"],
    "additionalProperties": False,
}

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "groq": "openai/gpt-oss-20b",
    "mock": "rules",
}


# ---------------------------------------------------------------------------
# Shared model of the market (also imported by auction_langgraph.py)
# ---------------------------------------------------------------------------

def make_catalog(n_operators, fish_min, fish_max, rng):
    """Create the fish of every operator. Product ids are global and unique."""
    products, next_id = [], 1
    for op_id in range(1, n_operators + 1):
        for _ in range(rng.randint(fish_min, fish_max)):
            ftype = rng.choice(FISH_TYPES)
            base_start, base_bottom = FISH_PRICES[ftype]
            start = round(base_start * rng.uniform(0.85, 1.15))
            bottom = round(base_bottom * rng.uniform(0.85, 1.15))
            products.append({
                "product_id": next_id,
                "operator_id": op_id,
                "product_type": ftype,
                "start_price": start,
                "bottom_price": bottom,
                "decrement": max(1, round(start * 0.1)),
            })
            next_id += 1
    return products


def make_merchants(n_merchants, budgets, personalities, rng):
    """Merchant profiles. The preferred fish is always chosen at random."""
    merchants = []
    for i in range(n_merchants):
        merchants.append({
            "merchant_id": i + 1,
            "budget": budgets[i % len(budgets)],
            "preference": rng.choice(FISH_TYPES),
            "personality": personalities[i % len(personalities)],
        })
    return merchants


def new_merchant_state(profile):
    state = dict(profile)
    state.update({
        "budget0": profile["budget"],
        "stock": {t: 0 for t in FISH_TYPES},
        "pending": {},          # product key -> price promised in a BUY not yet confirmed
        "seen_prices": {t: [] for t in FISH_TYPES},
        "sold_count": 0,
    })
    return state


def available_budget(state):
    return state["budget"] - sum(state["pending"].values())


def reserve_for_missing(state, ftype):
    """Money to keep aside for the types (other than ftype) still missing."""
    reserve = 0
    for t in FISH_TYPES:
        if t != ftype and state["stock"][t] == 0:
            seen = state["seen_prices"][t]
            reserve += (sum(seen) / len(seen)) if seen else FISH_PRICES[t][1] * 1.3
    return round(reserve)


def rule_decision(state, ftype, price, start_price):
    """Classical strategy: a price threshold that depends on the personality."""
    available = available_budget(state)
    if price > available:
        return "WAIT", f"Cannot afford {price} (available {available})."
    missing = state["stock"][ftype] == 0
    favourite = ftype == state["preference"]
    reserve = reserve_for_missing(state, ftype)
    personality = state["personality"]
    if personality != "greedy" and price > available - reserve:
        return "WAIT", f"Keeping {reserve} for the types still missing."

    ratio = price / start_price
    if personality == "greedy":
        limit = 0.9 if (missing or favourite) else 0.6
    elif personality == "cautious":
        limit = 0.55 if missing else (0.45 if favourite else 0.3)
    else:  # preference-driven
        limit = 0.85 if favourite else (0.55 if missing else 0.25)

    if ratio <= limit:
        why = "missing type" if missing else ("favourite fish" if favourite else "cheap extra")
        return "BUY", f"{personality}: price at {ratio:.0%} of start <= {limit:.0%} ({why})."
    return "WAIT", f"{personality}: price at {ratio:.0%} of start > {limit:.0%}."


def build_prompts(state, offer, start_price):
    ftype = offer["product_type"]
    missing = [t for t in FISH_TYPES if state["stock"][t] == 0]
    seen = {t: round(sum(v) / len(v)) for t, v in state["seen_prices"].items() if v}
    system = SYSTEM_PROMPT.format(
        merchant_id=state["merchant_id"],
        preference=state["preference"],
        personality=PERSONALITY_PROMPTS[state["personality"]],
    )
    user = USER_PROMPT.format(
        operator_id=offer["operator_id"], product_id=offer["product_id"],
        product_type=ftype, fish_name=FISH_NAMES[ftype],
        price=offer["price"], start_price=start_price,
        ratio=offer["price"] / start_price,
        preference=state["preference"],
        fav_text="your favourite type" if ftype == state["preference"] else "not your favourite type",
        available=available_budget(state), budget0=state["budget0"],
        H=state["stock"]["H"], S=state["stock"]["S"], T=state["stock"]["T"],
        missing=", ".join(missing) if missing else "none (collection complete)",
        reserve=reserve_for_missing(state, ftype),
        sold_count=state["sold_count"], seen=seen if seen else "none yet",
    )
    return system, user


class LLMClient:
    """Cognitive layer. Returns ({'action', 'reason'}, latency_seconds, tokens)."""

    def __init__(self, provider, model=None):
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self._client = None

    def decide(self, system, user, fallback=None):
        start = time.monotonic()
        if self.provider == "anthropic":
            decision, tokens = self._anthropic(system, user)
        elif self.provider == "groq":
            decision, tokens = self._groq(system, user)
        else:  # "mock": no network, mimics the LLM interface with the rules
            decision, tokens = dict(zip(("action", "reason"), fallback())), 0
        if decision.get("action") not in ("BUY", "WAIT"):
            raise ValueError(f"Invalid LLM answer: {decision}")
        return decision, time.monotonic() - start, tokens

    def _anthropic(self, system, user):
        import anthropic  # imported here so the rules mode does not need it
        if self._client is None:
            self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        response = self._client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": DECISION_SCHEMA},
            },
        )
        if response.stop_reason == "refusal":
            raise ValueError("The model refused to answer")
        text = next(b.text for b in response.content if b.type == "text")
        tokens = response.usage.input_tokens + response.usage.output_tokens
        return json.loads(text), tokens

    def _groq(self, system, user):
        import requests
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "decision", "strict": True,
                                    "schema": DECISION_SCHEMA},
                },
            },
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()
        content = result["choices"][0]["message"]["content"]
        return json.loads(content), result.get("usage", {}).get("total_tokens", 0)


def veto(state, ftype, price):
    """Hybrid mode: the reactive layer vetoes a BUY proposed by the LLM when,
    after paying, the merchant could no longer afford the types still missing.
    This catches the case budget == price that the hard constraint lets through."""
    reserve = reserve_for_missing(state, ftype)
    left = available_budget(state) - price
    if reserve > 0 and left < reserve:
        return True, f"after paying {price} only {left} would be left, {reserve} needed for missing types"
    return False, ""


def merchant_decide(state, offer, start_price, strategy, llm):
    """Full decision of a merchant: rules, LLM, or hybrid (LLM proposes, rules veto),
    always with the reactive safety net.

    Returns (action, reason, source, latency, tokens)."""
    ftype, price = offer["product_type"], offer["price"]
    rules = lambda: rule_decision(state, ftype, price, start_price)
    if strategy == "rules":
        action, reason = rules()
        return action, reason, "rules", 0.0, 0
    if price > available_budget(state):  # hard constraint: no LLM call needed
        return "WAIT", f"Cannot afford {price}.", "reactive", 0.0, 0
    system, user = build_prompts(state, offer, start_price)
    try:
        decision, latency, tokens = llm.decide(system, user, fallback=rules)
        if strategy == "hybrid" and decision["action"] == "BUY":
            vetoed, why = veto(state, ftype, price)
            if vetoed:
                return ("WAIT", f"VETO ({why}). LLM wanted BUY: {decision['reason']}",
                        "veto", latency, tokens)
        return decision["action"], decision["reason"], "llm", latency, tokens
    except Exception as error:  # network, rate limit, invalid JSON...
        action, reason = rules()
        return action, f"LLM error ({type(error).__name__}), rules used: {reason}", "fallback", 0.0, 0


def merchant_results(state):
    """Summary of one merchant at the end of the auction, with a simple score."""
    complete = all(state["stock"][t] > 0 for t in FISH_TYPES)
    preferred = state["stock"][state["preference"]]
    score = 10 * complete + 3 * preferred + sum(1 for t in FISH_TYPES if state["stock"][t] > 0)
    return {
        "Merchant": state["merchant_id"],
        "Personality": state["personality"],
        "Preference": state["preference"],
        "Budget": state["budget0"],
        "Spent": state["budget0"] - state["budget"],
        "Remaining": state["budget"],
        "H": state["stock"]["H"], "S": state["stock"]["S"], "T": state["stock"]["T"],
        "Fish": sum(state["stock"].values()),
        "Complete": int(complete),
        "Preferred": preferred,
        "Score": score,
    }


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(outdir, stamp, setup_rows, log_rows, result_rows, decision_rows):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    files = {
        "setup": (setup_rows, ["Merchant", "Preference", "Budget", "Personality", "Strategy", "Model"]),
        "log": (log_rows, ["Product", "Type", "Sale Price", "Merchant", "Operator",
                           "Start Price", "Bottom Price", "Rounds", "Time", "Buyers"]),
        "results": (result_rows, ["Merchant", "Personality", "Preference", "Budget", "Spent",
                                  "Remaining", "H", "S", "T", "Fish", "Complete",
                                  "Preferred", "Score"]),
        "decisions": (decision_rows, ["Merchant", "Product", "Type", "Price", "Action",
                                      "Source", "Latency", "Tokens", "Reason"]),
    }
    paths = []
    for name, (rows, fields) in files.items():
        path = outdir / f"{name}_{stamp}.csv"
        write_csv(path, rows, fields)
        paths.append(path)
    return paths


def base_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--operators", type=int, default=2, help="number of operators (sellers)")
    parser.add_argument("--merchants", type=int, default=3, help="number of merchants (buyers)")
    parser.add_argument("--fish-min", type=int, default=4, help="minimum fish per operator")
    parser.add_argument("--fish-max", type=int, default=6, help="maximum fish per operator")
    parser.add_argument("--budgets", default="100",
                        help="comma separated budgets, reused cyclically (e.g. 100 or 80,100,120)")
    parser.add_argument("--personalities", default="cautious,greedy,preference",
                        help="comma separated personalities assigned cyclically")
    parser.add_argument("--strategy", choices=["rules", "llm", "hybrid"], default="rules")
    parser.add_argument("--provider", choices=["anthropic", "groq", "mock"], default="anthropic")
    parser.add_argument("--model", default=None, help="LLM model (default depends on provider)")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducible runs")
    parser.add_argument("--outdir", default="results", help="folder for the CSV files")
    return parser


def parse_common(args):
    rng = random.Random(args.seed)
    budgets = [int(b) for b in args.budgets.split(",")]
    personalities = [p.strip() for p in args.personalities.split(",")]
    for p in personalities:
        if p not in PERSONALITIES:
            raise SystemExit(f"Unknown personality {p!r}. Use {PERSONALITIES}")
    if args.fish_min < 1 or args.fish_max < args.fish_min:
        raise SystemExit("Use 1 <= --fish-min <= --fish-max")
    catalog = make_catalog(args.operators, args.fish_min, args.fish_max, rng)
    profiles = make_merchants(args.merchants, budgets, personalities, rng)
    model = args.model or DEFAULT_MODELS[args.provider]
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]  # ms: fast runs never collide
    return rng, catalog, profiles, model, stamp


# ---------------------------------------------------------------------------
# osBrain agents
# ---------------------------------------------------------------------------

import osbrain  # noqa: E402
from osbrain import Agent, run_agent, run_nameserver  # noqa: E402

osbrain.config["SERIALIZER"] = "json"


class Operator(Agent):
    """Publishes fish (PUB) and receives BUY messages from merchants (PULL)."""

    def on_init(self):
        self.bind("PUB", alias="publish")
        self.bind("PULL", alias="bids", handler="on_bid")
        self.products, self.log, self.current = [], [], None
        self.done = False

    def setup(self, operator_id, products):
        self.operator_id = operator_id
        self.products = list(products)

    def start(self, tick):
        self.t0 = time.time()
        self.each(tick, "step")

    def broadcast(self):
        p = self.current
        self.send("publish", {
            "operator_id": self.operator_id,
            "product_id": p["product_id"],
            "product_type": p["product_type"],
            "price": p["price"],
        })

    def step(self):
        """Called every tick: new product, or lower price, or discard."""
        if self.done:
            return
        if self.current is None:
            if not self.products:
                self.done = True
                self.stop_all_timers()
                self.log_info("No more fish. Auction finished.")
                return
            self.current = dict(self.products.pop(0))
            self.current.update(price=self.current["start_price"], rounds=1)
            self.log_info(f"New fish {self.current['product_id']} "
                          f"({self.current['product_type']}) at {self.current['price']}")
            self.broadcast()
            return
        p = self.current
        if p["price"] <= p["bottom_price"]:
            self.close(None, 0)
            return
        p["price"] = max(p["bottom_price"], p["price"] - p["decrement"])
        p["rounds"] += 1
        self.broadcast()

    def on_bid(self, msg):
        p = self.current
        if (msg.get("msg") != "BUY" or p is None
                or msg["product_id"] != p["product_id"]):
            self.log_info(f"Ignored late BUY from merchant {msg.get('merchant_id')} "
                          f"for product {msg.get('product_id')}")
            return
        # First valid BUY wins (first come, first served). The sale price is
        # the current price, never higher than the price the merchant accepted.
        self.close(msg["merchant_id"], min(p["price"], msg.get("price", p["price"])))

    def close(self, merchant_id, price):
        p = self.current
        self.current = None
        sold = merchant_id is not None
        self.send("publish", {
            "operator_id": self.operator_id,
            "product_id": p["product_id"],
            "merchant_id": merchant_id if sold else -1,
            "price": price,
            "msg": "SOLD" if sold else "DISCARDED",
        })
        self.log.append({
            "Product": p["product_id"], "Type": p["product_type"],
            "Sale Price": price, "Merchant": merchant_id if sold else "",
            "Operator": self.operator_id, "Start Price": p["start_price"],
            "Bottom Price": p["bottom_price"], "Rounds": p["rounds"],
            "Time": round(time.time() - self.t0, 2),
        })
        if sold:
            self.log_info(f"SOLD product {p['product_id']} ({p['product_type']}) "
                          f"to merchant {merchant_id} for {price}")
        else:
            self.log_info(f"Product {p['product_id']} discarded at the bottom price")


class Merchant(Agent):
    """Reactive layer: receives offers, keeps state, sends BUY messages."""

    def on_init(self):
        self.state, self.decisions, self.start_prices, self.closed = None, [], {}, []
        self.busy = False

    def setup(self, profile, strategy, provider, model):
        self.state = new_merchant_state(profile)
        self.strategy = strategy
        self.llm = LLMClient(provider, model) if strategy != "rules" else None

    def on_message(self, msg):
        key = f"{msg['operator_id']}-{msg['product_id']}"
        if "msg" in msg:  # SOLD or DISCARDED
            self.on_close(key, msg)
            return
        if key in self.closed:
            return
        self.busy = True
        start_price = self.start_prices.setdefault(key, msg["price"])
        action, reason, source, latency, tokens = merchant_decide(
            self.state, msg, start_price, self.strategy, self.llm)
        self.decisions.append({
            "Merchant": self.state["merchant_id"], "Product": msg["product_id"],
            "Type": msg["product_type"], "Price": msg["price"], "Action": action,
            "Source": source, "Latency": round(latency, 3), "Tokens": tokens,
            "Reason": reason,
        })
        if action == "BUY" and msg["price"] <= available_budget(self.state):
            self.state["pending"][key] = msg["price"]
            self.send(f"op{msg['operator_id']}", {
                "operator_id": msg["operator_id"],
                "product_id": msg["product_id"],
                "merchant_id": self.state["merchant_id"],
                "price": msg["price"],
                "msg": "BUY",
            })
            self.log_info(f"BUY product {msg['product_id']} at {msg['price']}: {reason}")
        self.busy = False

    def on_close(self, key, msg):
        self.closed.append(key)
        self.state["pending"].pop(key, None)
        if msg["msg"] != "SOLD":
            return
        ftype = None
        for d in reversed(self.decisions):
            if d["Product"] == msg["product_id"]:
                ftype = d["Type"]
                break
        self.state["sold_count"] += 1
        if ftype:
            self.state["seen_prices"][ftype].append(msg["price"])
        if msg["merchant_id"] == self.state["merchant_id"]:
            self.state["budget"] -= msg["price"]
            self.state["stock"][ftype] += 1
            self.log_info(f"Bought product {msg['product_id']} ({ftype}) for "
                          f"{msg['price']}. Budget left: {self.state['budget']}")


def check_llm(provider, model, profile, product):
    """Quick test of the API key and the JSON answer, without osBrain."""
    state = new_merchant_state(profile)
    offer = dict(product, price=product["start_price"] // 2)
    system, user = build_prompts(state, offer, product["start_price"])
    print(user, "\n")
    rules = lambda: rule_decision(state, offer["product_type"], offer["price"],
                                  product["start_price"])
    decision, latency, tokens = LLMClient(provider, model).decide(system, user, rules)
    print(f"{provider}/{model} -> {decision}  ({latency:.2f}s, {tokens} tokens)")


def main():
    parser = base_parser("Dutch fish auction with osBrain (classical + LLM merchants)")
    parser.add_argument("--tick", type=float, default=None,
                        help="seconds between price drops (default 0.3 rules, 7 llm)")
    parser.add_argument("--check-llm", action="store_true",
                        help="make one LLM call, print the answer and exit")
    args = parser.parse_args()
    rng, catalog, profiles, model, stamp = parse_common(args)
    if args.check_llm:
        check_llm(args.provider, model, profiles[0], catalog[0])
        return
    tick = args.tick or (0.3 if args.strategy == "rules" else 7.0)

    ns = run_nameserver()
    try:
        operators = []
        for op_id in range(1, args.operators + 1):
            op = run_agent(f"Operator{op_id}", base=Operator)
            op.setup(op_id, [p for p in catalog if p["operator_id"] == op_id])
            operators.append(op)

        merchants = []
        for profile in profiles:
            m = run_agent(f"Merchant{profile['merchant_id']}", base=Merchant)
            m.setup(profile, args.strategy, args.provider, model)
            for op_id, op in enumerate(operators, start=1):
                m.connect(op.addr("publish"), handler="on_message")
                m.connect(op.addr("bids"), alias=f"op{op_id}")
            merchants.append(m)

        setup_rows = [{
            "Merchant": p["merchant_id"], "Preference": p["preference"],
            "Budget": p["budget"], "Personality": p["personality"],
            "Strategy": args.strategy, "Model": model if args.strategy != "rules" else "",
        } for p in profiles]
        print("=== SETUP ===")
        print(f"operators={args.operators} merchants={args.merchants} fish={len(catalog)} "
              f"strategy={args.strategy} tick={tick}s seed={args.seed}")
        for row in setup_rows:
            print(row)

        time.sleep(1.0)  # let the SUB sockets connect before publishing
        for op in operators:
            op.start(tick)

        max_rounds = max(len([p for p in catalog if p["operator_id"] == i])
                         for i in range(1, args.operators + 1)) * 12
        deadline = time.time() + max_rounds * tick + 60
        while not all(op.get_attr("done") for op in operators):
            if time.time() > deadline:
                print("Timeout: stopping the auction")
                break
            time.sleep(0.5)
        time.sleep(max(1.0, tick))  # last SOLD messages
        while any(m.get_attr("busy") for m in merchants):
            time.sleep(0.5)

        log_rows = sorted((row for op in operators for row in op.get_attr("log")),
                          key=lambda r: r["Product"])
        states = [m.get_attr("state") for m in merchants]
        decisions = [d for m in merchants for d in m.get_attr("decisions")]
        results = [merchant_results(s) for s in states]
        paths = write_outputs(args.outdir, stamp, setup_rows, log_rows, results, decisions)

        print("=== RESULTS ===")
        for r in results:
            print(r)
        print("Files:", *[str(p) for p in paths], sep="\n  ")
    finally:
        ns.shutdown()


if __name__ == "__main__":
    main()
