"""Pilot: coverage checks, monthly returns and a cumulative-return chart.

Run from the repo root (with the virtual environment active):

    python src/pilot_report.py

Reads every .xlsx in data/raw/pilot/ and writes to data/processed/pilot/
(both folders are ignored by git because the data is licensed).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_price_history import load_folder  # noqa: E402

RAW = Path("data/raw/pilot")
OUT = Path("data/processed/pilot")
EXPECTED_START, EXPECTED_END = "2016-12-31", "2026-11-30"
EXTREME_MOVE = 0.40  # flag monthly returns beyond +/-40%


def coverage(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker: dates, gaps and red flags."""
    expected = pd.date_range(EXPECTED_START, EXPECTED_END, freq="ME")
    rows = []
    for ticker, g in panel.groupby("ticker"):
        ret = g["close"].pct_change()
        rows.append(
            {
                "ticker": ticker,
                "first_month": g["date"].min().date(),
                "last_month": g["date"].max().date(),
                "months": len(g),
                "missing_months": len(set(expected) - set(g["date"])),
                "zero_volume_months": int((g["volume"] == 0).sum()),
                "moves_over_40pct": int((ret.abs() > EXTREME_MOVE).sum()),
                "worst_month": round(ret.min(), 3),
                "best_month": round(ret.max(), 3),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def adjustment_diagnostic(panel: pd.DataFrame) -> pd.DataFrame:
    """Turnover per share divided by the adjusted close.

    Turnover is raw VND and volume is adjusted only for share-count changes,
    so this ratio is about 1 in recent months and rises in older months by
    the cumulative cash-dividend adjustment. A ratio far from 1 in recent
    months, or one that jumps around, would signal a data problem.
    """
    p = panel.assign(ratio=panel["turnover_vnd"] / panel["volume"] / panel["close"])
    p["year"] = p["date"].dt.year
    return p.pivot_table(index="ticker", columns="year", values="ratio", aggfunc="median").round(2)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load_folder(RAW)

    panel["ret"] = panel.groupby("ticker")["close"].pct_change()
    panel.to_csv(OUT / "panel_monthly.csv", index=False)

    cov = coverage(panel)
    print("\nCOVERAGE AND RED FLAGS")
    print(cov.to_string())
    cov.to_csv(OUT / "coverage.csv")

    print("\nADJUSTMENT DIAGNOSTIC (median of turnover/volume/close, by year)")
    print(adjustment_diagnostic(panel).to_string())

    returns = panel.pivot(index="date", columns="ticker", values="ret").dropna(how="all")
    equal_weight = returns.mean(axis=1)
    print("\nMONTHLY RETURN SUMMARY")
    # CAGR is the geometric (compounded) annual return. Do NOT annualise the
    # average monthly return: for volatile stocks that overstates growth.
    months = returns.count()
    summary = pd.DataFrame(
        {
            "months": months,
            "cagr": (1 + returns.fillna(0)).prod() ** (12 / months) - 1,
            "ann_vol": returns.std() * np.sqrt(12),
        }
    )
    summary["cagr_per_vol"] = summary["cagr"] / summary["ann_vol"]
    summary["total_multiple"] = (1 + returns.fillna(0)).prod()
    print(summary.round(3).to_string())
    ew = equal_weight.dropna()
    print(f"\nEqual-weight (monthly rebalanced, today's 'survivor' names, hindsight pick): "
          f"CAGR {(1 + ew).prod() ** (12 / len(ew)) - 1:.1%}, ann. vol {ew.std() * np.sqrt(12):.1%}")

    cum = (1 + returns.fillna(0)).cumprod()
    cum_ew = (1 + equal_weight).cumprod()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for t in cum.columns:
        ax.plot(cum.index, cum[t], lw=1.2, label=t)
    ax.plot(cum_ew.index, cum_ew, color="black", lw=2.4, label="Equal-weight")
    ax.set_yscale("log")
    ax.set_title("Pilot: growth of 1 VND invested (adjusted prices, monthly, log scale)")
    ax.set_ylabel("Cumulative return (x)")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "cumulative_returns.png", dpi=150)
    print(f"\nSaved: {OUT/'panel_monthly.csv'}, {OUT/'coverage.csv'}, {OUT/'cumulative_returns.png'}")


if __name__ == "__main__":
    main()
