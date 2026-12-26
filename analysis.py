"""
Reads every results/<experiment>/*.csv file and produces the tables and the
figures for the report in results/analysis/.

    python analysis.py            (or: python analysis.py other_results_folder)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = ROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)


def load(kind):
    frames = []
    for path in sorted(ROOT.glob(f"*/{kind}_*.csv")):
        if path.parent.name == "analysis":
            continue
        df = pd.read_csv(path)
        df["Experiment"] = path.parent.name
        df["Run"] = path.stem.split("_", 1)[1]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


results, log, decisions = load("results"), load("log"), load("decisions")
if results.empty:
    sys.exit(f"No results found in {ROOT}/. Run the experiments first.")

# --- 1. Merchant performance per experiment and personality -----------------
summary = (results.groupby(["Experiment", "Personality"])
           .agg(runs=("Run", "nunique"), score=("Score", "mean"),
                complete=("Complete", "mean"), preferred=("Preferred", "mean"),
                fish=("Fish", "mean"), spent=("Spent", "mean"))
           .round(2).reset_index())
summary.to_csv(OUT / "summary_personality.csv", index=False)
print("Merchant performance by experiment and personality\n", summary.to_string(index=False), "\n")

# --- 2. Market efficiency: sold fish, discarded fish, price paid --------------
log["Sold"] = log["Merchant"].notna()
log["Ratio"] = log["Sale Price"] / log["Start Price"]
market = (log.groupby("Experiment")
          .agg(fish=("Product", "count"), sold=("Sold", "mean"),
               price_ratio=("Ratio", lambda r: r[log.loc[r.index, "Sold"]].mean()),
               rounds=("Rounds", "mean"))
          .round(3).reset_index())
market.to_csv(OUT / "summary_market.csv", index=False)
print("Market by experiment\n", market.to_string(index=False), "\n")

# --- 3. LLM usage -------------------------------------------------------------
if not decisions.empty and (decisions["Source"] == "llm").any():
    llm = decisions[decisions["Source"].isin(["llm", "fallback", "veto"])]
    usage = (llm.groupby("Experiment")
             .agg(calls=("Action", "count"), buy_rate=("Action", lambda a: (a == "BUY").mean()),
                  latency=("Latency", "mean"), tokens=("Tokens", "sum"),
                  fallbacks=("Source", lambda s: (s == "fallback").sum()),
                  vetoes=("Source", lambda s: (s == "veto").sum()))
             .round(3).reset_index())
    usage.to_csv(OUT / "summary_llm.csv", index=False)
    print("LLM usage\n", usage.to_string(index=False), "\n")
    examples = llm[llm["Action"] == "BUY"].groupby("Experiment").head(5)
    examples[["Experiment", "Merchant", "Type", "Price", "Action", "Reason"]].to_csv(
        OUT / "llm_reason_examples.csv", index=False)

# --- Figures ------------------------------------------------------------------
pivot = summary.pivot(index="Experiment", columns="Personality", values="score")
ax = pivot.plot(kind="bar", figsize=(8, 4.5))
ax.set_ylabel("Mean score"); ax.set_title("Merchant score by personality")
ax.legend(title="Personality"); plt.xticks(rotation=20, ha="right"); plt.tight_layout()
plt.savefig(OUT / "score_by_personality.png", dpi=150); plt.close()

pivot = summary.pivot(index="Experiment", columns="Personality", values="complete")
ax = pivot.plot(kind="bar", figsize=(8, 4.5))
ax.set_ylabel("Share of merchants with H, S and T"); ax.set_ylim(0, 1.05)
ax.set_title("Collection completed"); plt.xticks(rotation=20, ha="right"); plt.tight_layout()
plt.savefig(OUT / "complete_by_personality.png", dpi=150); plt.close()

sold = log[log["Sold"]]
groups = [g["Ratio"].values for _, g in sold.groupby("Experiment")]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.boxplot(groups, tick_labels=sorted(sold["Experiment"].unique()))
ax.set_ylabel("Sale price / start price"); ax.set_title("How much of the start price is paid")
plt.xticks(rotation=20, ha="right"); plt.tight_layout()
plt.savefig(OUT / "price_ratio.png", dpi=150); plt.close()

multi = results.groupby("Experiment")["Budget"].transform("nunique") > 1
if multi.any():
    by_budget = (results[multi].groupby(["Experiment", "Personality", "Budget"])["Score"]
                 .mean().unstack())
    ax = by_budget.plot(kind="bar", figsize=(8, 4.5))
    ax.set_ylabel("Mean score"); ax.set_title("Score by initial budget (experiments with mixed budgets)")
    ax.set_xlabel(""); ax.legend(title="Budget")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    plt.savefig(OUT / "score_by_budget.png", dpi=150); plt.close()

print("Tables and figures written to", OUT)
