"""Read the Vietnam 1-year benchmark yield (RIC VN1YT=RR) exported from LSEG Workspace.

The file is a rolling BENCHMARK bond series, not a constant-maturity yield: the
underlying bond changes over time, so it is only a rough risk-free proxy.
Bid and ask yields always differ by a fixed 0.100, so we use their midpoint.
Yields are percent per year (as quoted; the page does not state the unit).

Timing: the yield observed at the END of month t-1 is the rate you could earn
during month t, so `rf_month` in row t is built from the previous month-end yield.
"""
import openpyxl
import pandas as pd


def load_riskfree(path) -> pd.DataFrame:
    ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))

    h = next(i for i, r in enumerate(rows) if r and "Exchange Date" in r and "BidYld" in r)
    col = {name: j for j, name in enumerate(rows[h]) if name}
    needed = ["Exchange Date", "BidYld", "AskYld"]
    missing = [c for c in needed if c not in col]
    if missing:
        raise ValueError(f"columns not found in {path}: {missing}")

    data = [
        (r[col["Exchange Date"]], r[col["BidYld"]], r[col["AskYld"]])
        for r in rows[h + 1 :]
        if r and hasattr(r[col["Exchange Date"]], "year")
    ]
    df = pd.DataFrame(data, columns=["date", "bid_yld", "ask_yld"])
    df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
    if df["date"].duplicated().any():
        raise ValueError("duplicate months in the yield file")
    df = df.sort_values("date").reset_index(drop=True)

    df["yld_pct"] = (df["bid_yld"].astype(float) + df["ask_yld"].astype(float)) / 2
    monthly_rate = (1 + df["yld_pct"] / 100) ** (1 / 12) - 1
    df["rf_month"] = monthly_rate.shift(1)  # yield at end of t-1 applies to month t
    return df
