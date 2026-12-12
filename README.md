# Vietnam Factor Investing

## Research question
Do well-known equity factors (momentum, reversal, low volatility, illiquidity)
generate risk-adjusted returns on Vietnam's stock market after
accounting for transaction costs and liquidity constraints?

## Approach
- Build factor signals using only information available at each rebalance date
- Form equal-weighted quintile portfolios and long-short spreads (value-weighting is future work)
- Test alpha with market-model regressions (equal-weight market and total-return index, net of a risk-free proxy) and with regressions on the other factors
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
Work in progress (updated December 2026).

Done
- [x] Monthly panel with eligibility rules that avoid look-ahead (history, last-month trading, liquidity)
- [x] Four price-based factors: 12-1 momentum, 1-month reversal, low volatility, illiquidity
- [x] Quintile portfolios and long-short spreads with Newey-West t-statistics
- [x] Transaction costs and turnover, sub-periods, Sharpe ratios
- [x] Alpha against an equal-weight market and a total-return index, in excess of a risk-free proxy
- [x] Parameter sensitivity checks and multi-factor regressions

Not done yet
- [ ] Size and value factors (need historical market capitalisation and book value on a basis free of dividend adjustment)
- [ ] Delisted stocks (survivorship bias is disclosed, not removed)
- [x] Final report in `report/` (LaTeX source and PDF)

Provisional result: over the 95-month sample, none of the four factors shows stable,
statistically significant alpha after costs. The sample is short, so this is weak evidence
of absence, not proof of absence. Details and limitations will be in `report/`.

## Report

Full write-up: [`report/factor-investing-vietnam-hose.pdf`](report/factor-investing-vietnam-hose.pdf)

**Headline result.** None of four factors (momentum, short-term reversal, low volatility, illiquidity) shows stable, statistically significant risk-adjusted returns after assumed transaction costs on HOSE equities, 2019-2026 (95 months). This is weak evidence of absence, not proof of absence: a long-short spread needs about 1.2% per month to reach t = 2.

**Scope.** Size and value tests are pending (they need historical market capitalisation and book value free of dividend adjustment). Transaction costs (0.15% buy, 0.25% sell) are assumptions, not verified fees. Known biases: survivorship, selection of the download universe, short sample.


## Report

Full write-up: [`report/factor-investing-vietnam-hose.pdf`](report/factor-investing-vietnam-hose.pdf) (LaTeX source in the same folder).

**Headline result.** None of four factors (momentum, short-term reversal, low volatility, illiquidity) shows stable, statistically significant risk-adjusted returns after assumed transaction costs on HOSE equities, 2019-2026 (95 months). This is weak evidence of absence, not proof of absence: a long-short spread needs about 1.2% per month to reach t = 2.

**What stands out.** Short-term reversal loses money after costs because it turns over about 81% of the portfolio each month. The illiquidity premium looks largest but is concentrated in the least-liquid stocks and in 2019-2022, so it is likely a paper premium that is hard to trade.

**Scope and caveats.** Size and value tests are pending (they need historical market capitalisation and book value free of dividend adjustment). Transaction costs (0.15% buy, 0.25% sell) are assumptions, not verified fees. Known biases: survivorship, selection of the download universe, short sample.
