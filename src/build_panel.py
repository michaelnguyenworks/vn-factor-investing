"""Build the monthly stock panel from the LSEG Price History exports.

Run from the repo root:
    python src/build_panel.py                      # reads data/raw/pilot and data/raw/full
    python src/build_panel.py data/raw/full --out data/processed/full

Rules (decided with the QA of 127 downloads):
1. Each ticker is put on a full month-end calendar from its first to its last
   month, so a missing month becomes an explicit NaN row, not a silent jump.
2. Return in month t = close_t / close_(t-1) - 1, only when BOTH closes exist.
   Nothing is forward-filled. A return across a gap or an empty month is NaN.
3. 'traded' in month t means volume > 0 and turnover > 0 (both present).
4. Trailing liquidity = median monthly turnover over the 6 months up to and
   including t (empty months count as 0).
5. A stock may be HELD in month t only if, using information known at the END
   of month t-1 (no look-ahead):
     - it has at least MIN_RET_MONTHS valid monthly returns so far,
     - it traded in month t-1,
     - its trailing liquidity is not in the bottom LIQ_DROP_PCT of that month's
       cross-section (ranked among stocks that pass the first two tests),
   and the return for month t exists. That flag is `eligible`.
6. Extreme months are FLAGGED (`extreme`), never dropped. `ret_w` is the return
   winsorised at 1%/99% within each month, for a robustness check.

Close is adjusted for cash dividends and bonus shares (total-return-like).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_price_history import load_folder  # noqa: E402

MIN_RET_MONTHS = 24
TURNOVER_WINDOW = 6
LIQ_DROP_PCT = 0.20
BIG_MOVE = 0.40
WINSOR = (0.01, 0.99)


def _one_ticker(g: pd.DataFrame) -> pd.DataFrame:
    ticker = g["ticker"].iloc[0]
    g = g.sort_values("date").set_index("date")
    idx = pd.date_range(g.index.min(), g.index.max(), freq="ME")
    g = g.reindex(idx)

    close, vol, turn = g["close"], g["volume"], g["turnover_vnd"]
    ret = close / close.shift(1) - 1  # NaN if either close is missing; no filling
    traded = ((vol > 0) & (turn > 0)).astype(bool)

    first_valid = close.first_valid_index()
    turn0 = turn.fillna(0).where(idx >= first_valid)  # empty month = 0 once listed
    med = turn0.rolling(TURNOVER_WINDOW, min_periods=TURNOVER_WINDOW).median()

    out = pd.DataFrame(
        {
            "ticker": ticker,
            "date": idx,
            "close": close.values,
            "volume": vol.values,
            "turnover_vnd": turn.values,
            "ret": ret.values,
            "traded": traded.values,
            # information known at the START of month t (= end of t-1)
            "n_ret_prev": ret.notna().cumsum().shift(1, fill_value=0).values,
            "traded_prev": traded.shift(1, fill_value=False).values,
            "liq_prev": med.shift(1).values,
        }
    )
    return out


def build_panel(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"]) + pd.offsets.MonthEnd(0)
    if raw.duplicated(["ticker", "date"]).any():
        raise ValueError("duplicate ticker-month after month-end alignment")

    p = pd.concat([_one_ticker(g) for _, g in raw.groupby("ticker")], ignore_index=True)

    p["hist_ok"] = (p["n_ret_prev"] >= MIN_RET_MONTHS) & p["traded_prev"] & p["liq_prev"].notna()

    p["liq_pct"] = np.nan
    ok = p["hist_ok"]
    p.loc[ok, "liq_pct"] = p[ok].groupby("date")["liq_prev"].rank(pct=True)
    p["liquid"] = p["liq_pct"] > LIQ_DROP_PCT

    p["eligible"] = p["hist_ok"] & p["liquid"] & p["ret"].notna()
    p["extreme"] = p["ret"].abs() > BIG_MOVE

    def clip(s):
        return s.clip(s.quantile(WINSOR[0]), s.quantile(WINSOR[1]))

    p["ret_w"] = np.nan
    el = p["eligible"]
    p.loc[el, "ret_w"] = p[el].groupby("date")["ret"].transform(clip)

    return p.sort_values(["ticker", "date"]).reset_index(drop=True)


def summarise(p: pd.DataFrame) -> None:
    print(f"tickers: {p['ticker'].nunique()}   rows: {len(p)}")
    print(f"rows with a return: {p['ret'].notna().sum()}")
    print(f"rows with no close (empty or gap month): {p['close'].isna().sum()}")
    print(f"rows eligible to hold: {p['eligible'].sum()}")

    print("\nWHY ROWS WITH A RETURN ARE NOT ELIGIBLE")
    r = p[p["ret"].notna()]
    print(f"  fewer than {MIN_RET_MONTHS} returns so far: {(r['n_ret_prev'] < MIN_RET_MONTHS).sum()}")
    print(f"  did not trade last month:  {(~r['traded_prev']).sum()}")
    print(f"  bottom {int(LIQ_DROP_PCT*100)}% liquidity: {(r['hist_ok'] & ~r['liquid']).sum()}")

    per = p[p["eligible"]].groupby("date")["ticker"].count()
    print("\nELIGIBLE STOCKS PER MONTH, BY YEAR (min / mean / max)")
    by_year = per.groupby(per.index.year).agg(["min", "mean", "max"]).round(1)
    print(by_year.to_string())
    thin = per[per < 20]
    if len(thin):
        print(f"\nWARNING: {len(thin)} months have fewer than 20 eligible stocks "
              f"(first {thin.index.min():%Y-%m}, last {thin.index.max():%Y-%m})")

    ex = p[p["extreme"] & p["eligible"]]
    print(f"\nextreme (>{int(BIG_MOVE*100)}%) months among eligible rows: {len(ex)} "
          f"of {p['eligible'].sum()} ({len(ex)/max(p['eligible'].sum(),1):.2%})")


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Build the monthly panel from LSEG exports")
    ap.add_argument("folders", nargs="*", default=["data/raw/pilot", "data/raw/full"],
                    help="folders of exported .xlsx files (default: pilot and full)")
    ap.add_argument("--out", default="data/processed/full", help="output folder")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.concat([load_folder(f) for f in args.folders], ignore_index=True)
    print("folders:", ", ".join(args.folders))
    panel = build_panel(raw)
    summarise(panel)

    path = out_dir / "panel_monthly.csv"
    panel.to_csv(path, index=False)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
