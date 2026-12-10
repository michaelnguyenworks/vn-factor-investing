"""Quick quality check for a folder of monthly Price History exports.

Usage (from the repo root, with the venv active):
    python src/qa_batch.py data/raw/full

Prints, for every ticker in the folder:
  * coverage: first/last month, number of months, gaps inside the listed
    period, months with zero volume;
  * every month with an absolute move above 40%, with context to help tell a
    real event from a data problem:
      vol_ratio  = month volume / median volume of the previous 6 months
      px_ratio   = (turnover / volume) / close; far from ~1 can mean the price
                   fell or rose a lot inside the month, or a missed adjustment
      n_over20   = how many tickers in THIS folder moved more than 20% in the
                   same month (a market-wide event shows up in many tickers)
      median_ret = median return of all tickers in the folder that month
Nothing is deleted or changed. Extreme months are real data; we flag, not drop.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_price_history import load_folder  # noqa: E402

BIG_MOVE = 0.40
MARKET_MOVE = 0.20


def main(folder: str) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)

    df = load_folder(folder).sort_values(["ticker", "date"]).reset_index(drop=True)
    df["ret"] = df.groupby("ticker")["close"].pct_change()
    df["px_ratio"] = (df["turnover_vnd"] / df["volume"]) / df["close"]
    med6 = df.groupby("ticker")["volume"].transform(lambda s: s.rolling(6).median().shift(1))
    df["vol_ratio"] = df["volume"] / med6

    all_months = pd.date_range(df["date"].min(), df["date"].max(), freq="ME")

    rows = []
    for t, g in df.groupby("ticker"):
        expected = all_months[(all_months >= g["date"].min()) & (all_months <= g["date"].max())]
        gaps = len(set(expected.to_period("M")) - set(g["date"].dt.to_period("M")))
        rows.append(
            {
                "ticker": t,
                "first": g["date"].min().strftime("%Y-%m"),
                "last": g["date"].max().strftime("%Y-%m"),
                "months": len(g),
                "gaps_inside": gaps,
                "zero_vol": int((g["volume"].fillna(0) <= 0).sum()),
                "n_over40": int((g["ret"].abs() > BIG_MOVE).sum()),
                "worst": round(g["ret"].min(), 3),
                "best": round(g["ret"].max(), 3),
            }
        )
    cov = pd.DataFrame(rows).set_index("ticker")
    print(f"\nFOLDER: {folder}   tickers: {len(cov)}   files loaded without duplicates")
    print("\nCOVERAGE (gaps_inside = missing months between first and last)")
    print(cov.to_string())

    flags = []
    if (cov["gaps_inside"] > 0).any():
        flags.append("gaps inside the listed period: " + ", ".join(cov.index[cov["gaps_inside"] > 0]))
    if (cov["zero_vol"] > 0).any():
        flags.append("zero-volume months: " + ", ".join(cov.index[cov["zero_vol"] > 0]))
    short = cov[cov["months"] < 120]
    if len(short):
        flags.append("fewer than 120 months: " + ", ".join(f"{t} ({m})" for t, m in short["months"].items()))
    print("\nRED FLAGS")
    print("\n".join(" - " + f for f in flags) if flags else " none")

    df["big_mkt"] = df["ret"].abs() > MARKET_MOVE
    n_over20 = df.groupby("date")["big_mkt"].sum()
    med_ret = df.groupby("date")["ret"].median()
    big = df[df["ret"].abs() > BIG_MOVE].copy()
    big["n_over20"] = big["date"].map(n_over20)
    big["median_ret"] = big["date"].map(med_ret)
    big["date"] = big["date"].dt.strftime("%Y-%m")
    cols = ["ticker", "date", "ret", "vol_ratio", "px_ratio", "n_over20", "median_ret"]
    print(f"\nMONTHS WITH A MOVE ABOVE {BIG_MOVE:.0%}: {len(big)}")
    if len(big):
        print(big[cols].round(3).to_string(index=False))
    else:
        print(" none")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/qa_batch.py <folder with .xlsx exports>")
    main(sys.argv[1])
