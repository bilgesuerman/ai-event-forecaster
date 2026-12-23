"""Run the rolling-origin backtest and write tables and figures to results/.

    python backtest.py            # uses Claude if an API key is available, otherwise rules only
    python backtest.py --no-llm   # rules-based event scoring only (free, offline after first download)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import load_events, load_rates, to_weekly
from src.events import LLMScorer, RuleScorer, event_signal, has_credentials
from src.models import backtest, calibrate_event_scale, diebold_mariano, metrics

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="skip Claude and use only the keyword scorer")
    ap.add_argument("--start", default="2021-01-01", help="first forecast origin")
    ap.add_argument("--horizon", type=int, default=4, help="weeks ahead")
    ap.add_argument("--refresh", action="store_true", help="re-download exchange rates")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    prices = to_weekly(load_rates(refresh=args.refresh))
    events = load_events()
    print(f"{len(prices)} weekly observations ({prices.index[0].date()} to {prices.index[-1].date()}), {len(events)} events")

    scored = {"rule": RuleScorer().score(events)}
    if not args.no_llm:
        if has_credentials():
            print("Scoring events with Claude ...")
            scored["LLM"] = LLMScorer().score(events)
        else:
            print("No ANTHROPIC_API_KEY found: running without the LLM scorer (see README).")

    for name, df in scored.items():
        df.to_csv(RESULTS / f"scored_events_{name.lower()}.csv", index=False)
        scale, n = calibrate_event_scale(prices, df, prices.index[-1])
        print(f"Event-study scale ({name}): {scale:+.4f} log points per unit impact, from {n} events")

    print("Running backtest ...")
    bt = backtest(prices, scored, start=args.start, horizon=args.horizon)
    bt.to_csv(RESULTS / "backtest_forecasts.csv", index=False)
    m = metrics(bt)
    m.to_csv(RESULTS / "metrics.csv", index=False)

    pd.set_option("display.width", 140)
    for h in sorted(m["h"].unique()):
        print(f"\n--- horizon {h} week(s) ---")
        print(m[m["h"] == h].drop(columns="h").sort_values("RMSE").to_string(index=False, float_format="%.4f"))

    print("\nDiebold-Mariano tests vs. AR(1) without events (negative = event model better):")
    dm_rows = []
    event_models = [m for m in bt["model"].unique() if "events)" in m]
    for name in event_models:
        for h in (1, args.horizon):
            stat, p = diebold_mariano(bt, name, "AR(1) - no events", h)
            dm_rows.append({"model": name, "h": h, "DM": stat, "p_value": p})
            print(f"  {name:24s} h={h}: DM={stat:+.3f}  p={p:.3f}")
    pd.DataFrame(dm_rows).to_csv(RESULTS / "diebold_mariano.csv", index=False)

    # Figure 1: price history with event pressure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(prices.index, prices.values, color="#1f4e79")
    ax1.set_ylabel("USD/TRY")
    ax1.set_title("USD/TRY weekly rate and event pressure")
    for name, df in scored.items():
        ax2.plot(prices.index, event_signal(df, prices.index).values, label=f"{name} scores")
    ax2.axhline(0, color="grey", lw=0.6)
    ax2.set_ylabel("event pressure\n(+ = lira weakens)")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_series_events.png", dpi=150)

    # Figure 2: RMSE by horizon
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, g in m.groupby("model"):
        ax.plot(g["h"], g["RMSE"], marker="o", label=name)
    ax.set_xlabel("forecast horizon (weeks)")
    ax.set_ylabel("RMSE (TRY)")
    ax.set_title(f"Backtest error by horizon (origins from {args.start})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_rmse_by_horizon.png", dpi=150)
    print(f"\nResults written to {RESULTS}")


if __name__ == "__main__":
    main()
