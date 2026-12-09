# Data

Raw and processed data are **not** committed (see `.gitignore`): the source
data is licensed and must not be redistributed.

## Where files go
- `raw/`        exports exactly as downloaded from the data provider
- `processed/`  cleaned files produced by code in `src/`

## Data log
Source details, quality checks and decisions are kept in the project's
data log spreadsheet, and summarised in the report's data section.

## Conventions
- One file per field and frequency, e.g. `prices_monthly.csv`
- Keep the ticker format of the provider (e.g. `FPT.HM`) in raw files
- Never edit raw files by hand; fix problems in code so results can be reproduced
