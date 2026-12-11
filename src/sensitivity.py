"""Parameter-sensitivity checks: do the conclusions survive reasonable changes?

Run from the repo root (after src/build_panel.py):
    python src/sensitivity.py > data/processed/full/sensitivity.txt

For each factor we change ONE thing at a time from the base case and report
  LS   = mean monthly Q_top - Q_bottom spread and its Newey-West t-stat
  TOP  = mean monthly (top group - equal-weight market) and its t-stat
Base case: 5 groups, drop bottom 20% liquidity, at least 24 return months,
full sample, raw returns.

Changes tested: number of groups (3/5/10), liquidity filter (none/20%/40%),
history requirement (24/36 months), sample (full / without 2020 / without
Covid crash months Feb-Jun 2020), winsorised returns, and the signal window
(momentum lookback, volatility window, liquidity window).
No look-ahead: signals use information up to the end of month t-1 only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from factors_quintiles import _tstat

DEFAULT_PANEL = "data/processed/full/panel_monthly.csv"


def signals(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    g = p.groupby("ticker")
    close = g["close"]
    prev_ret = g["ret"].shift(1)
    for L in (6, 9, 12):  # lookback L months, skipping the latest month
        p[f"mom_{L}_1"] = close.shift(2) / close.shift(L + 1) - 1
    p["rev_1m"] = -prev_ret
    for w in (6, 12, 24):
        v = prev_ret.groupby(p["ticker"]).rolling(w, min_periods=w).std()
        p[f"lowvol_{w}m"] = -v.reset_index(level=0, drop=True)
    for w in (3, 6, 12):
        m = (
            p.assign(_t=p["turnover_vnd"].fillna(0))
            .groupby("ticker")["_t"]
            .transform(lambda s: s.shift(1).rolling(w, min_periods=w).median())
        )
        p[f"illiq_{w}m"] = -np.log(m.where(m > 0))
    return p


def eligible(p: pd.DataFrame, drop: float = 0.20, min_hist: int = 24) -> pd.Series:
    ok = (p["n_ret_prev"] >= min_hist) & p["traded_prev"] & p["liq_pct"].notna() & p["ret"].notna()
    return ok & (p["liq_pct"] > drop)


def run(p, signal, mask, nq=5, ret_col="ret", skip=None):
    rows = []
    use = p[mask & p[signal].notna() & p[ret_col].notna()]
    if skip is not None:
        use = use[~skip.loc[use.index]]
    for date, d in use.groupby("date"):
        if len(d) < 5 * nq:
            continue
        q = pd.qcut(d[signal].rank(method="first"), nq, labels=False)
        r = d[ret_col].groupby(q).mean()
        rows.append({"date": date, "top": r.iloc[-1], "bot": r.iloc[0], "ew": d[ret_col].mean()})
    out = pd.DataFrame(rows).set_index("date")
    out["LS"] = out["top"] - out["bot"]
    out["TOP"] = out["top"] - out["ew"]
    return out


def line(label, out):
    m1, t1 = _tstat(out["LS"])
    m2, t2 = _tstat(out["TOP"])
    return f"  {label:<34s} LS {m1:+6.2%} (t {t1:+5.2f})   TOP-EW {m2:+6.2%} (t {t2:+5.2f})   n={len(out)}"


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PANEL)
    p = signals(pd.read_csv(path, parse_dates=["date"]))
    base = eligible(p)
    year2020 = p["date"].dt.year == 2020
    covid = (p["date"] >= "2020-02-01") & (p["date"] <= "2020-06-30")

    factors = {
        "mom_12_1": ["mom_6_1", "mom_9_1"],
        "rev_1m": [],
        "lowvol_12m": ["lowvol_6m", "lowvol_24m"],
        "illiq_6m": ["illiq_3m", "illiq_12m"],
    }
    for f, alts in factors.items():
        sig = f
        print(f"\n==================== {f} ====================")
        print(line("BASE (5 groups)", run(p, sig, base)))
        for nq in (3, 10):
            print(line(f"{nq} groups", run(p, sig, base, nq=nq)))
        print(line("no liquidity filter", run(p, sig, eligible(p, drop=0.0))))
        print(line("drop bottom 40% liquidity", run(p, sig, eligible(p, drop=0.40))))
        print(line("history >= 36 months", run(p, sig, eligible(p, min_hist=36))))
        print(line("without 2020", run(p, sig, base, skip=year2020)))
        print(line("without Feb-Jun 2020", run(p, sig, base, skip=covid)))
        print(line("winsorised returns", run(p, sig, base, ret_col="ret_w")))
        for a in alts:
            print(line(f"signal window: {a}", run(p, a, base)))
    print(
        "\nREAD: a result is robust only if sign and rough size survive most rows. "
        "|t| < 2 everywhere means the data cannot tell the factor apart from zero."
    )


if __name__ == "__main__":
    main()
