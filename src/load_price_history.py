"""Read monthly 'Price History' exports from LSEG Workspace.

Each exported .xlsx holds one instrument. The file starts with a block of
summary tables (e.g. volume-at-price), and the monthly price table begins at
the row whose first cell is 'Exchange Date'. This module finds that row, so it
does not matter how long the summary block above it is.

Columns kept: close, open, low, high, volume (shares), turnover_vnd (VND).
Close, open, low and high are ADJUSTED for cash dividends and bonus shares.
Volume is adjusted for share-count changes only. Turnover is raw VND.
"""
from pathlib import Path

import openpyxl
import pandas as pd

RENAME = {
    "Exchange Date": "date",
    "Close": "close",
    "Open": "open",
    "Low": "low",
    "High": "high",
    "Volume": "volume",
    "Turnover - VND": "turnover_vnd",
}


def load_one(path) -> pd.DataFrame:
    """Load one exported file into a tidy DataFrame (one row per month)."""
    ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))

    first_tokens = [str(r[0]).split()[0] for r in rows if r[0] and str(r[0]).split()]
    # HOSE stocks end in ".HM". An index RIC starts with a dot (e.g. ".VNI").
    ticker = next((t for t in first_tokens if t.endswith(".HM")), None) or next(
        (t for t in first_tokens if t.startswith(".") and t[1:].isalnum()), None
    )
    if ticker is None:
        raise ValueError(f"No ticker (.HM stock or .INDEX) found in {path}")
    header_idx = next(i for i, r in enumerate(rows) if r[0] == "Exchange Date")
    header = [c for c in rows[header_idx] if c]

    data = [
        r[: len(header)]
        for r in rows[header_idx + 1 :]
        if hasattr(r[0], "year")  # real date rows only
    ]
    df = pd.DataFrame(data, columns=header)
    df = df[[c for c in RENAME if c in df.columns]].rename(columns=RENAME)
    df["date"] = pd.to_datetime(df["date"])
    df.insert(0, "ticker", ticker)
    return df.sort_values("date").reset_index(drop=True)


def load_folder(folder) -> pd.DataFrame:
    """Load every .xlsx in a folder and stack them into one long table."""
    files = sorted(Path(folder).glob("*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No .xlsx files found in {folder}")
    frames = [load_one(f) for f in files]
    panel = pd.concat(frames, ignore_index=True)
    dupes = panel.duplicated(["ticker", "date"]).sum()
    if dupes:
        raise ValueError(f"{dupes} duplicate ticker-month rows: the same ticker was exported twice")
    return panel
