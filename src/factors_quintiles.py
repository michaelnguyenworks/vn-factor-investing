"""Compute factor signals and quintile portfolios from the monthly panel.

Run from the repo root (after src/build_panel.py):
    python src/factors_quintiles.py

Timing (no look-ahead): every signal in row t uses information up to the END of
month t-1 only. The portfolio formed at the end of t-1 earns the return of
month t. Only rows with eligible == True are used.

Factors from prices and turnover alone (size and value need market cap and
fundamentals, which we do not have yet). Q5 is always the quintile the factor
EXPECTS to do best, Q1 the worst:
  mom_12_1    high  = winner: return from t-13 to t-2 (skips the latest month)
  rev_1m      high  = last month's LOSER (short-term reversal)
  lowvol_12m  high  = LOW volatility (std of the last 12 monthly returns)
  illiq_6m    high  = LEAST liquid (6-month median turnover, log)

Portfolios are equal-weighted. Results are GROSS of transaction costs.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FACTORS = ["mom_12_1", "rev_1m", "lowvol_12m", "illiq_6m"]
MIN_STOCKS = 25  # minimum eligible stocks with a signal to form quintiles in a month


def add_signals(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    g = p.groupby("ticker")
    close = g["close"]

    p["mom_12_1"] = close.shift(2) / close.shift(13) - 1
    prev_ret = g["ret"].shift(1)
    p["rev_1m"] = -prev_ret
    vol12 = prev_ret.groupby(p["ticker"]).rolling(12, min_periods=12).std()
    p["lowvol_12m"] = -vol12.reset_index(level=0, drop=True)
    p["illiq_6m"] = -np.log(p["liq_prev"].where(p["liq_prev"] > 0))
    return p


def quintile_returns(p: pd.DataFrame, signal: str, ret_col: str = "ret", min_n: int = MIN_STOCKS):
    """Monthly equal-weight return of each quintile (1 = worst, 5 = best expected)."""
    rows = []
    use = p[p["eligible"] & p[signal].notna() & p[ret_col].notna()]
    for date, d in use.groupby("date"):
        if len(d) < min_n:
            continue
        q = pd.qcut(d[signal].rank(method="first"), 5, labels=False) + 1
        r = d[ret_col].groupby(q).mean()
        row = {f"Q{int(k)}": v for k, v in r.items()}
        row["date"] = date
        row["n"] = len(d)
        row["EW_all"] = d[ret_col].mean()
        rows.append(row)
    out = pd.DataFrame(rows).set_index("date")
    out["LS"] = out["Q5"] - out["Q1"]
    return out


def _tstat(x: pd.Series, lags: int = 3):
    """Mean and Newey-West t-stat of a monthly series."""
    import statsmodels.api as sm

    x = x.dropna()
    fit = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.params[0]), float(fit.tvalues[0])


def cagr(x: pd.Series) -> float:
    x = x.dropna()
    return (1 + x).prod() ** (12 / len(x)) - 1


def summarise(name: str, q: pd.DataFrame, qw: pd.DataFrame) -> None:
    cols = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    print(f"\n=== {name}   ({len(q)} months, {q.index.min():%Y-%m} to {q.index.max():%Y-%m}) ===")
    print("CAGR      " + "  ".join(f"{c}:{cagr(q[c]):7.1%}" for c in cols) + f"  EW_all:{cagr(q['EW_all']):7.1%}")
    print("ann vol   " + "  ".join(f"{c}:{q[c].std()*np.sqrt(12):7.1%}" for c in cols))
    m, t = _tstat(q["LS"])
    mw, tw = _tstat(qw["LS"])
    print(f"Long-short Q5-Q1, mean per month: {m:+.2%}  (Newey-West t = {t:+.2f})")
    print(f"  same with winsorised returns:   {mw:+.2%}  (t = {tw:+.2f})")
    print(f"  months Q5 > Q1: {(q['LS'] > 0).mean():.0%}")


def plot(q: pd.DataFrame, name: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        ax.plot((1 + q[c].fillna(0)).cumprod(), label=c)
    ax.plot((1 + q["EW_all"].fillna(0)).cumprod(), "k--", label="EW all")
    ax.set_yscale("log")
    ax.set_title(f"{name}: cumulative return by quintile (gross, equal-weight)")
    ax.legend(ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    panel_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/full/panel_monthly.csv")
    out_dir = panel_path.parent
    panel = pd.read_csv(panel_path, parse_dates=["date"])
    p = add_signals(panel)

    all_q = {}
    for f in FACTORS:
        q = quintile_returns(p, f, "ret")
        qw = quintile_returns(p, f, "ret_w")
        summarise(f, q, qw)
        plot(q, f, out_dir / f"quintiles_{f}.png")
        all_q[f] = q

    pd.concat(all_q, names=["factor"]).to_csv(out_dir / "quintile_returns.csv")
    print(f"\nsaved quintile_returns.csv and quintiles_<factor>.png in {out_dir}")
    print("NOTE: gross of costs; equal-weight; sample is short, read t-stats with care.")


if __name__ == "__main__":
    main()
