# Vietnam Factor Investing

## Research question
Do well-known equity factors (momentum, value, size, low volatility)
generate risk-adjusted returns on Vietnam's stock market after
accounting for transaction costs and liquidity constraints?

## Approach
- Build factor signals using only information available at each rebalance date
- Form quintile portfolios (equal- and value-weighted) and long-short spreads
- Test alpha with CAPM and a Fama-French-style multi-factor regression
- Stress-test results: sub-periods, liquidity filters, transaction costs

## Repository layout
```
data/raw/        Raw downloads (not committed: licensed data)
data/processed/  Cleaned datasets (not committed)
src/             Reusable code: data loading, signals, backtest, regressions
notebooks/       Exploration and figures
report/          Final write-up
```

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python check_environment.py
```

## Data
Prices and fundamentals come from a licensed provider and are **not** included
in this repository. See `data/README.md` for what to place where and how the
data was checked.

Raw and processed data are not included in this repository. Price histories were
exported from LSEG Workspace under a licence that does not permit redistribution.
Place your own monthly Price History exports (Adjusted Data on) in data/raw/
and run the scripts in src/ to reproduce the analysis.

## Status
Work in progress. Findings and limitations will be documented in `report/`.
