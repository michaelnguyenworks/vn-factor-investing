"""Multi-factor regressions: is a factor's alpha explained by the OTHER factors?

Run from the repo root (after src/factors_quintiles.py):
    python src/multifactor.py > data/processed/full/multifactor.txt

Uses data/processed/full/quintile_returns.csv. Factors available now:
  MKT   equal-weight market return in excess of the risk-free rate
  MOM, REV, LVOL, ILLQ   the long-short (Q5 - Q1) spreads of our four signals

For each factor we regress its spread (and its long-only Q5, in excess of rf)
on MKT plus the other three spreads, with Newey-West (3 lags) t-stats.
  alpha/yr = monthly intercept x 12.
Reading: if alpha shrinks toward zero once the other factors are included, the
factor is (partly) a repackaging of them. ILLQ is a liquidity/size proxy; the
real size factor and value need market cap and book value (not loaded yet).

Optional benchmark: if data/raw/benchmark/vnalltri_monthly.xlsx exists (the
VN-All-Share TOTAL-RETURN index, RIC .VNALLTRI), alpha vs it is also shown.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_price_history import load_one  # noqa: E402
from robustness import BENCH_DIR, load_benchmarks  # noqa: E402

NAMES = {"mom_12_1": "MOM", "rev_1m": "REV", "lowvol_12m": "LVOL", "illiq_6m": "ILLQ"}
Q_PATH = Path("data/processed/full/quintile_returns.csv")
TR_PATH = BENCH_DIR / "vnalltri_monthly.xlsx"


def fit(y: pd.Series, X: pd.DataFrame):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    res = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return res, len(d)


def fmt(res, cols):
    out = f"alpha {res.params['const'] * 12:+6.1%} (t {res.tvalues['const']:+5.2f})"
    out += "   betas: " + "  ".join(f"{c} {res.params[c]:+5.2f}({res.tvalues[c]:+4.1f})" for c in cols)
    return out


def main():
    q = pd.read_csv(Q_PATH, parse_dates=["date"])
    wide = {f: q[q["factor"] == f].set_index("date") for f in NAMES}
    first = next(iter(wide.values()))
    vni, rf = load_benchmarks()
    rf = rf.reindex(first.index) if rf is not None else pd.Series(0.0, index=first.index)
    if rf.isna().any():
        rf = rf.fillna(rf.mean())
    print("risk-free:", "loaded" if (BENCH_DIR / "vn1y_yield_monthly.xlsx").exists() else "NOT FOUND (set to 0)")

    mkt = (first["EW_all"] - rf).rename("MKT")
    ls = pd.DataFrame({NAMES[f]: wide[f]["LS"] for f in NAMES})
    top = {NAMES[f]: wide[f]["Q5"] - rf for f in NAMES}

    print("\nCORRELATION of monthly series (MKT excess; LS spreads)")
    print(pd.concat([mkt, ls], axis=1).corr().round(2).to_string())

    print("\nA. SPREAD (Q5-Q1) on MKT + the other three spreads")
    for n in ls:
        others = [c for c in ls if c != n]
        res, k = fit(ls[n], pd.concat([mkt, ls[others]], axis=1))
        base, _ = fit(ls[n], mkt.to_frame())
        print(f"  {n:<5s} MKT only: alpha {base.params['const'] * 12:+6.1%} (t {base.tvalues['const']:+5.2f})"
              f"  |  with others: " + fmt(res, ["MKT"] + others) + f"   n={k}")

    print("\nB. LONG-ONLY Q5 (excess of rf) on MKT + the other three spreads  (gross of costs)")
    for n in ls:
        others = [c for c in ls if c != n]
        res, k = fit(top[n], pd.concat([mkt, ls[others]], axis=1))
        print(f"  {n:<5s} " + fmt(res, ["MKT"] + others) + f"   n={k}")

    if TR_PATH.exists():
        t = load_one(TR_PATH)
        t["date"] = pd.to_datetime(t["date"]) + pd.offsets.MonthEnd(0)
        tr = (t.set_index("date").sort_index()["close"].pct_change() - rf).rename("TR").reindex(first.index)
        print("\nC. Q5 alpha vs VN-All-Share TOTAL-RETURN index (excess of rf)")
        for n in ls:
            res, k = fit(top[n], tr.to_frame())
            print(f"  {n:<5s} " + fmt(res, ["TR"]) + f"   n={k}")
    else:
        print("\nC. (skipped: data/raw/benchmark/vnalltri_monthly.xlsx not found)")

    print("\nNOTE: 95 monthly observations and up to 4 regressors: t-stats are noisy; "
          "ILLQ is only a proxy for size; value and true size are still missing.")


if __name__ == "__main__":
    main()
