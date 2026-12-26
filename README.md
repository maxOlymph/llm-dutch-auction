# LLM Dutch Auction

A multi-agent fish auction where the buyers can decide with hand-written rules, with a large language model, or with both. I built the same market twice, with asynchronous message passing ([osBrain](https://github.com/opensistemas-hub/osbrain)) and as a synchronous graph ([LangGraph](https://github.com/langchain-ai/langgraph)), to compare how each approach behaves.

**Main result:** the LLM on its own did worse than simple rules. Letting the LLM propose and a small rule veto its bad purchases gave the best outcome.

| Strategy (LangGraph, seeds 1-3) | Merchants that met their goal | Fish sold | Price paid / start price | LLM calls |
|---|---|---|---|---|
| Rules | 5 of 9 | 83% | 0.53 | 0 |
| LLM only | 1 of 9 | 69% | 0.66 | 49 |
| **Hybrid: LLM + veto** | **7 of 9** | 86% | 0.56 | 235 |

<sub>All three strategies ran on the same auctions. With only three runs each, read this as a trend, not as a precise measurement.</sub>

![Web dashboard of the auction](docs/dashboard.png)

## How it works

Each fish starts at a high price that drops step by step until a merchant buys it. If it reaches its minimum price unsold, it is discarded. Each merchant has a limited budget, a favourite fish and a personality (cautious, greedy or preference-driven). The goal is to get at least one hake, one sole and one tuna, and then as many of the favourite as possible.

```mermaid
flowchart LR
    E{{Evaluator}} -- fish left --> A[Operator announces fish and price]
    E -- no fish left --> F([End])
    A --> M[Merchants decide in parallel: BUY / WAIT]
    M --> B[[Barrier: wait for every answer]]
    B --> R[Operator sells, lowers the price or discards]
    R --> S[Merchants update budget and stock in parallel]
    S --> E
```

Each merchant has two layers:

- **Reactive layer (Python):** keeps the budget and stock, and enforces the hard limits. A merchant can never spend more than it has.
- **Cognitive layer (LLM):** answers `BUY` or `WAIT` with a short reason, constrained to a JSON schema. If the call fails, the merchant falls back to the rules.

In hybrid mode, the reactive layer also vetoes any purchase that would leave the merchant unable to afford the fish it still needs.

## Quick start

Requires Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# No API key needed
python auction_langgraph.py --strategy rules --seed 1
python auction_osbrain.py --strategy rules --seed 1
```

To use a real LLM, set a key first:

```bash
export ANTHROPIC_API_KEY=...     # or GROQ_API_KEY, adding --provider groq
python auction_langgraph.py --strategy hybrid --provider anthropic --seed 1
```

Web dashboard, at http://localhost:8000:

```bash
python dashboard.py
```

Run any script with `--help` to change the number of operators and merchants, the budgets, the personalities or the model.

## Experiments

I ran 29 simulations across 8 setups. The raw data is in [`results/`](results), so you can rebuild every table and chart without an API key:

```bash
python analysis.py
```

![Share of merchants that completed their collection](results/analysis/complete_by_personality.png)

What I learned:

- **Valid output is not the same as a good decision.** All the LLM answers were valid JSON, but the model sometimes argued against a purchase and bought anyway.
- **The LLM bought too early.** On its own it paid more, ran out of money and missed later fish. In hybrid mode, 130 of its 175 purchase attempts were vetoed.
- **The veto has a cost.** Hybrid mode made almost five times as many LLM calls, and compared with the rules it only helped the greedy merchant.
- **The execution model changes the outcome.** With osBrain the fastest message wins, so results vary between runs. LangGraph needs an explicit tie-breaking policy, which makes the rule-based runs reproducible.

The full analysis is in the [technical report](docs/report.pdf).

## Project structure

| File | Purpose |
|---|---|
| `auction_osbrain.py` | Market model, rules, LLM client and the asynchronous version |
| `auction_langgraph.py` | Synchronous version as a LangGraph graph |
| `dashboard.py` | Web dashboard that runs the auction step by step |
| `run_experiments.sh` | Runs all the experiments |
| `analysis.py` | Builds the tables and charts |

## About

Built by [Maksym Semenchuk](https://www.linkedin.com/in/maxolymph), December 2026.

Released under the [MIT License](LICENSE).
