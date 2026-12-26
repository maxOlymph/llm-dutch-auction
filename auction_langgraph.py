"""
Dutch fish auction with LangGraph (synchronous graph).

The osBrain auction is migrated to a graph of agents. Every round runs:

    evaluator -> operator_k (announce) -> merchant_1..N (decide, in parallel)
              -> bids (mailbox / barrier) -> resolve_k (operator k)
              -> settle_1..N (in parallel) -> evaluator

* evaluator: supervises the rounds. It chooses whose turn it is (operators take
  turns, one fish each) and stops the simulation when no fish is left.
* operator_k / resolve_k: operator k announces its fish and current price, then
  collects all the BUY messages of the round, sells or lowers the price, and
  discards the fish when it was not sold at the bottom price.
* merchant_i (decide): receives the broadcast and calls its LLM (or the rules).
* settle_i: the merchant updates its own budget and stock with the outcome.

Synchronous model: all the merchants answer the same offer in the same round,
so the operator can see several BUY messages at once. Tie-breaking policy:
  1. merchants that do not have this type of fish yet (they need it);
  2. merchants whose favourite fish is this type;
  3. a seeded random draw (reproducible with --seed).

Examples:
    python auction_langgraph.py --strategy rules
    python auction_langgraph.py --strategy llm --provider anthropic
    python auction_langgraph.py --print-graph
"""

import operator as op
import random
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from auction_osbrain import (
    LLMClient, available_budget, base_parser, merchant_decide,
    merchant_results, new_merchant_state, parse_common, write_outputs,
)


def merge_dicts(left, right):
    return {**left, **right}


class AuctionState(TypedDict):
    round: int
    finished: bool
    turn: int                                   # operator whose fish is on sale
    inventories: Annotated[dict, merge_dicts]   # operator -> list of remaining fish
    auction: dict                               # fish on sale and its current price
    offer: dict                                 # last broadcast message
    bids: Annotated[dict, merge_dicts]          # merchant -> {"action", "reason"}
    outcome: dict                               # SOLD / DISCARDED / ACTIVE
    merchants: Annotated[dict, merge_dicts]     # merchant -> local state
    log: Annotated[list, op.add]                # one row per closed fish
    decisions: Annotated[list, op.add]          # every BUY/WAIT with its reason


class Evaluator:
    def __init__(self, n_operators, max_rounds):
        self.n_operators = n_operators
        self.max_rounds = max_rounds

    def __call__(self, state: AuctionState):
        if state["auction"].get("status") == "ACTIVE":
            return {"round": state["round"] + 1}      # same fish, next price
        # Previous fish closed (or first round): next operator with fish left.
        for step in range(1, self.n_operators + 1):
            candidate = (state["turn"] + step - 1) % self.n_operators + 1
            if state["inventories"][str(candidate)]:
                if state["round"] >= self.max_rounds:
                    break
                return {"turn": candidate, "round": state["round"] + 1}
        return {"finished": True}

    @staticmethod
    def route(state: AuctionState):
        return END if state["finished"] else f"operator_{state['turn']}"


class OperatorNode:
    def __init__(self, operator_id, seed):
        self.operator_id = operator_id
        self.seed = seed

    def announce(self, state: AuctionState):
        """Broadcast the fish: a new one at the start price, or the current one."""
        auction = state["auction"]
        update = {}
        if auction.get("status") != "ACTIVE":
            remaining = list(state["inventories"][str(self.operator_id)])
            fish = remaining.pop(0)
            auction = dict(fish, price=fish["start_price"], rounds=1, status="ACTIVE")
            update["inventories"] = {str(self.operator_id): remaining}
        update["auction"] = auction
        update["offer"] = {
            "operator_id": self.operator_id,
            "product_id": auction["product_id"],
            "product_type": auction["product_type"],
            "price": auction["price"],
        }
        return update

    def resolve(self, state: AuctionState):
        """Collect all BUY messages of the round and close or lower the price."""
        auction = dict(state["auction"])
        price = auction["price"]
        buyers = [name for name, bid in state["bids"].items()
                  if bid["action"] == "BUY"
                  and available_budget(state["merchants"][name]) >= price]
        if buyers:
            winner = self.tie_break(buyers, auction, state["merchants"])
            auction["status"] = "SOLD"
            return {
                "auction": auction,
                "outcome": {"msg": "SOLD", "merchant_id": winner, "price": price,
                            "product_id": auction["product_id"],
                            "product_type": auction["product_type"]},
                "log": [self.row(auction, price, state["merchants"][winner]["merchant_id"],
                                 len(buyers))],
            }
        if price <= auction["bottom_price"]:
            auction["status"] = "DISCARDED"
            return {"auction": auction,
                    "outcome": {"msg": "DISCARDED", "product_id": auction["product_id"]},
                    "log": [self.row(auction, 0, "", 0)]}
        auction["price"] = max(auction["bottom_price"], price - auction["decrement"])
        auction["rounds"] += 1
        return {"auction": auction, "outcome": {"msg": "ACTIVE"}}

    def tie_break(self, buyers, auction, merchants):
        if len(buyers) == 1:
            return buyers[0]
        rng = random.Random(f"{self.seed}-{auction['product_id']}")
        ftype = auction["product_type"]

        def priority(name):
            m = merchants[name]
            return (m["stock"][ftype] == 0, m["preference"] == ftype, rng.random())

        return max(sorted(buyers), key=priority)

    def row(self, auction, price, merchant, n_buyers):
        return {
            "Product": auction["product_id"], "Type": auction["product_type"],
            "Sale Price": price, "Merchant": merchant, "Operator": self.operator_id,
            "Start Price": auction["start_price"], "Bottom Price": auction["bottom_price"],
            "Rounds": auction["rounds"], "Time": round(time.time() - START_TIME, 2),
            "Buyers": n_buyers,
        }


class MerchantNode:
    def __init__(self, name, strategy, llm):
        self.name = name
        self.strategy = strategy
        self.llm = llm

    def decide(self, state: AuctionState):
        me = state["merchants"][self.name]
        offer = state["offer"]
        start_price = state["auction"]["start_price"]
        action, reason, source, latency, tokens = merchant_decide(
            me, offer, start_price, self.strategy, self.llm)
        return {
            "bids": {self.name: {"action": action, "reason": reason}},
            "decisions": [{
                "Merchant": me["merchant_id"], "Product": offer["product_id"],
                "Type": offer["product_type"], "Price": offer["price"],
                "Action": action, "Source": source, "Latency": round(latency, 3),
                "Tokens": tokens, "Reason": reason,
            }],
        }

    def settle(self, state: AuctionState):
        outcome = state["outcome"]
        if outcome["msg"] != "SOLD":
            return {}
        me = dict(state["merchants"][self.name])
        ftype = outcome["product_type"]
        me["seen_prices"] = {t: list(v) for t, v in me["seen_prices"].items()}
        me["seen_prices"][ftype].append(outcome["price"])
        me["sold_count"] += 1
        if outcome["merchant_id"] == self.name:
            me["budget"] -= outcome["price"]
            me["stock"] = dict(me["stock"], **{ftype: me["stock"][ftype] + 1})
        return {"merchants": {self.name: me}}


def bids_ready(state: AuctionState):
    """Mailbox node: waits for every merchant (barrier) before the operator."""
    return {}


class Simulation:
    def __init__(self, catalog, profiles, strategy, provider, model, seed, n_operators):
        self.catalog, self.profiles = catalog, profiles
        self.n_operators = n_operators
        llm = LLMClient(provider, model) if strategy != "rules" else None
        self.operators = [OperatorNode(i, seed) for i in range(1, n_operators + 1)]
        self.merchants = [MerchantNode(f"m{p['merchant_id']}", strategy, llm) for p in profiles]
        max_rounds = len(catalog) * 15
        self.evaluator = Evaluator(n_operators, max_rounds)
        # 6 supersteps per round plus margin.
        self.config = {"recursion_limit": 6 * max_rounds + 20}
        self.app = self.build_graph()

    def build_graph(self):
        graph = StateGraph(AuctionState)
        graph.add_node("evaluator", self.evaluator)
        graph.add_node("bids", bids_ready)
        graph.add_edge(START, "evaluator")
        operator_nodes = [f"operator_{o.operator_id}" for o in self.operators]
        graph.add_conditional_edges("evaluator", Evaluator.route, operator_nodes + [END])

        decides, settles = [], []
        for m in self.merchants:
            graph.add_node(f"decide_{m.name}", m.decide)
            graph.add_node(f"settle_{m.name}", m.settle)
            decides.append(f"decide_{m.name}")
            settles.append(f"settle_{m.name}")

        for o in self.operators:
            announce, resolve = f"operator_{o.operator_id}", f"resolve_{o.operator_id}"
            graph.add_node(announce, o.announce)
            graph.add_node(resolve, o.resolve)
            for d in decides:
                graph.add_edge(announce, d)         # broadcast
            for s in settles:
                graph.add_edge(resolve, s)          # SOLD / DISCARDED / new price

        graph.add_edge(decides, "bids")             # barrier: every merchant answered
        graph.add_conditional_edges(
            "bids", lambda s: f"resolve_{s['turn']}",
            [f"resolve_{o.operator_id}" for o in self.operators])
        graph.add_edge(settles, "evaluator")        # barrier: every merchant settled
        return graph.compile()

    def initial_state(self):
        inventories = {str(i): [p for p in self.catalog if p["operator_id"] == i]
                       for i in range(1, self.n_operators + 1)}
        return AuctionState(
            round=0, finished=False, turn=0, inventories=inventories,
            auction={}, offer={}, bids={}, outcome={},
            merchants={f"m{p['merchant_id']}": new_merchant_state(p) for p in self.profiles},
            log=[], decisions=[],
        )

    def run(self):
        return self.app.invoke(self.initial_state(), self.config)


START_TIME = time.time()


def main():
    global START_TIME
    parser = base_parser("Dutch fish auction with LangGraph (LLM merchants + evaluator)")
    parser.add_argument("--print-graph", action="store_true",
                        help="print the Mermaid diagram of the graph and exit")
    args = parser.parse_args()
    rng, catalog, profiles, model, stamp = parse_common(args)
    sim = Simulation(catalog, profiles, args.strategy, args.provider, model,
                     args.seed, args.operators)
    if args.print_graph:
        print(sim.app.get_graph().draw_mermaid())
        return

    setup_rows = [{
        "Merchant": p["merchant_id"], "Preference": p["preference"],
        "Budget": p["budget"], "Personality": p["personality"],
        "Strategy": args.strategy, "Model": model if args.strategy != "rules" else "",
    } for p in profiles]
    print("=== SETUP ===")
    print(f"operators={args.operators} merchants={args.merchants} fish={len(catalog)} "
          f"strategy={args.strategy} seed={args.seed}")
    for row in setup_rows:
        print(row)

    START_TIME = time.time()
    final = sim.run()

    for row in final["log"]:
        who = f"merchant {row['Merchant']}" if row["Merchant"] != "" else "nobody (discarded)"
        print(f"Product {row['Product']} ({row['Type']}) -> {who} for {row['Sale Price']}")
    log_rows = sorted(final["log"], key=lambda r: r["Product"])
    results = [merchant_results(s) for s in final["merchants"].values()]
    paths = write_outputs(args.outdir, stamp, setup_rows, log_rows, results, final["decisions"])
    print(f"=== RESULTS ({final['round']} rounds, {time.time() - START_TIME:.1f}s) ===")
    for r in results:
        print(r)
    print("Files:", *[str(p) for p in paths], sep="\n  ")


if __name__ == "__main__":
    main()
