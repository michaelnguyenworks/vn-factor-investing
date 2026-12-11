"""Robustness checks for the factor quintile portfolios.

Run from the repo root (after src/build_panel.py):
    python src/robustness.py

For every factor in src/factors_quintiles.py it prints:
  A. ALPHA vs the equal-weight market of all eligible stocks (EW_all), with beta
     and a Newey-West t-stat, for Q1..Q5 and for the long-short Q5-Q1.
     Quintile returns are measured in EXCESS of the risk-free rate (CAPM style), so
     the last column is a real Sharpe ratio. A2 repeats the alpha against the VN-Index.
  B. SUBPERIODS: 2019-2022 versus 2023-2026.
  C. COSTS: one-way turnover and returns NET of assumed transaction costs.

Assumptions you MUST verify before quoting any number (edit the constants):
  COST_BUY   0.15%  brokerage on purchases
  COST_SELL  0.25%  brokerage 0.15% + 0.10% securities transaction tax on sales
  Risk-free: Vietnam 1-year BENCHMARK yield (VN1YT=RR), a rolling bond series and only a
             rough proxy. VN-Index is a PRICE index (no dividends) while our stock closes are
             adjusted for dividends, so alpha vs the VN-Index is overstated by roughly the
             index's dividend yield. EW_all is the like-for-like benchmark.
Turnover ignores weight drift within the month. Short-leg borrowing costs and
the fact that shorting is impractical in Vietnam are NOT modelled: read LS as a
theoretical spread, and Q5 alone as the investable long-only portfolio.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_price_history import load_one  # noqa: E402
from load_riskfree import load_riskfree  # noqa: E402
from factors_quintiles import FACTORS, MIN_STOCKS, add_signals, cagr, quintile_returns  # noqa: E402

COST_BUY = 0.0015
COST_SELL = 0.0025
BENCH_DIR = Path("data/raw/benchmark")
SPLIT = "2023-01-01"
LAGS = 3


def members(p: pd.DataFrame, signal: str, min_n: int = MIN_STOCKS) -> pd.DataFrame:
    """Which stocks sit in which quintile each month (same rule as quintile_returns)."""
    use = p[p["eligible"] & p[signal].notna() & p["ret"].notna()]
    parts = []
    for date, d in use.groupby("date"):
        if len(d) < min_n:
            continue
        q = pd.qcut(d[signal].rank(method="first"), 5, labels=False) + 1
        parts.append(pd.DataFrame({"date": date, "ticker": d["ticker"].values, "q": q.values}))
    return pd.concat(parts, ignore_index=True)


def turnover(m: pd.DataFrame, k: int) -> pd.DataFrame:
    """Share of the portfolio bought and sold each month for quintile k (equal-weight)."""
    prev, rows = None, {}
    for date, d in m[m["q"] == k].groupby("date"):
        w = pd.Series(1.0 / len(d), index=d["ticker"].values)
        if prev is not None:
            idx = prev.index.union(w.index)
            diff = w.reindex(idx, fill_value=0.0) - prev.reindex(idx, fill_value=0.0)
            rows[date] = (diff.clip(lower=0).sum(), (-diff).clip(lower=0).sum())
        prev = w
    return pd.DataFrame(rows, index=["buy", "sell"]).T


def alpha_beta(y: pd.Series, x: pd.Series):
    d = pd.concat([y, x], axis=1).dropna()
    X = sm.add_constant(d.iloc[:, 1].values)
    fit = sm.OLS(d.iloc[:, 0].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
    return float(fit.params[0]) * 12, float(fit.params[1]), float(fit.tvalues[0])


def mean_t(x: pd.Series):
    x = x.dropna()
    fit = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
    return float(fit.params[0]), float(fit.tvalues[0])


def sharpe(x: pd.Series) -> float:
    """Annualised mean over annualised volatility of a series (pass EXCESS returns for Sharpe)."""
    x = x.dropna()
    return float(x.mean() * 12 / (x.std() * np.sqrt(12)))


def load_benchmarks(bench_dir: Path = BENCH_DIR):
    """VN-Index monthly return and risk-free monthly rate, or None if the files are missing."""
    vni = rf = None
    vni_path, rf_path = bench_dir / "vni_monthly.xlsx", bench_dir / "vn1y_yield_monthly.xlsx"
    if vni_path.exists():
        v = load_one(vni_path)
        v["date"] = pd.to_datetime(v["date"]) + pd.offsets.MonthEnd(0)
        v = v.set_index("date").sort_index()
        vni = v["close"] / v["close"].shift(1) - 1
    if rf_path.exists():
        r = load_riskfree(rf_path).set_index("date")
        rf = r["rf_month"]
    return vni, rf


def report(name: str, p: pd.DataFrame, rf: pd.Series | None = None, vni: pd.Series | None = None) -> None:
    q = quintile_returns(p, name, "ret")
    mkt = q["EW_all"]
    rf_m = rf.reindex(q.index) if rf is not None else pd.Series(0.0, index=q.index)
    if rf is not None and rf_m.isna().any():
        rf_m = rf_m.fillna(rf_m.mean())
    mkt_ex = mkt - rf_m
    print(f"\n==================== {name} ====================")

    print("A. ALPHA vs EW market, EXCESS of risk-free (monthly regression; alpha = monthly x 12)")
    print("      alpha/yr   beta   t(alpha)   Sharpe")
    for c in ["Q1", "Q2", "Q3", "Q4", "Q5", "LS"]:
        y = q[c] if c == "LS" else q[c] - rf_m
        a, b, t = alpha_beta(y, mkt_ex)
        tag = "  (spread, no rf; mean/vol)" if c == "LS" else ""
        print(f"  {c:3s} {a:+8.1%} {b:6.2f} {t:+9.2f} {sharpe(y):+9.2f}{tag}")
    print(f"  EW_all Sharpe {sharpe(mkt_ex):+.2f}   (risk-free avg {rf_m.mean() * 12:.2%}/yr)")

    if vni is not None:
        v = vni.reindex(q.index)
        v_ex = v - rf_m
        print("\nA2. ALPHA vs VN-Index (PRICE index, no dividends: alpha overstated by the index's dividend yield)")
        print("      alpha/yr   beta   t(alpha)")
        for c in ["Q1", "Q5", "LS"]:
            y = q[c] if c == "LS" else q[c] - rf_m
            a, b, t = alpha_beta(y, v_ex)
            print(f"  {c:3s} {a:+8.1%} {b:6.2f} {t:+9.2f}")
        print(f"  VN-Index CAGR {cagr(v):.1%} vs EW_all {cagr(mkt):.1%} over {v.notna().sum()} months")

    print(f"\nB. SUBPERIODS (split at {SPLIT[:7]})")
    for label, part in [("2019-2022", q[q.index < SPLIT]), ("2023-2026", q[q.index >= SPLIT])]:
        m, t = mean_t(part["LS"])
        print(f"  {label} ({len(part)} months): LS {m:+.2%}/month (t = {t:+.2f}); "
              f"CAGR Q1 {cagr(part['Q1']):.1%}  Q5 {cagr(part['Q5']):.1%}  EW {cagr(part['EW_all']):.1%}")

    print(f"\nC. COSTS (assumed buy {COST_BUY:.2%}, sell {COST_SELL:.2%})")
    mem = members(p, name)
    cost, net = {}, {}
    for k in (1, 5):
        tv = turnover(mem, k)
        idx = tv.index.intersection(q.index)
        cost[k] = tv.loc[idx, "buy"] * COST_BUY + tv.loc[idx, "sell"] * COST_SELL
        net[k] = q.loc[idx, f"Q{k}"] - cost[k]
        print(f"  Q{k}: one-way turnover {tv['buy'].mean():.0%}/month; "
              f"CAGR gross {cagr(q.loc[idx, f'Q{k}']):.1%} -> net {cagr(net[k]):.1%}")
    idx = cost[5].index.intersection(cost[1].index)
    ls_gross = q.loc[idx, "LS"]
    ls_net = ls_gross - cost[5].loc[idx] - cost[1].loc[idx]  # trading BOTH legs costs money
    mg, tg = mean_t(ls_gross)
    mn, tn = mean_t(ls_net)
    print(f"  LS: gross {mg:+.2%}/month (t = {tg:+.2f}) -> net {mn:+.2%}/month (t = {tn:+.2f})")
    y5 = net[5] - rf_m.loc[net[5].index]
    a5, b5, t5 = alpha_beta(y5, mkt_ex.loc[y5.index])
    print(f"  Long-only Q5 NET alpha vs EW market: {a5:+.1%}/yr (beta {b5:.2f}, t = {t5:+.2f}, "
          f"Sharpe {sharpe(y5):+.2f})")


def main():
    panel_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/full/panel_monthly.csv")
    p = add_signals(pd.read_csv(panel_path, parse_dates=["date"]))
    vni, rf = load_benchmarks()
    print("benchmarks:", "VN-Index " + ("loaded" if vni is not None else "MISSING"),
          "| risk-free " + ("loaded" if rf is not None else "MISSING (using 0)"))
    for f in FACTORS:
        report(f, p, rf, vni)
    print("\nNOTES: costs are ASSUMPTIONS to verify; no borrowing costs; the risk-free series is a rolling "
          "benchmark bond (rough proxy); VN-Index excludes dividends; the sample is ~95 months, so |t| < 2 "
          "is not evidence either way.")


if __name__ == "__main__":
    main()
