# Contributing

Thank you for your interest in `caramelab`.

## Development set-up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Ground rules

- **The forecasting mathematics is frozen per release.** `tests/test_*.py` contains numerical regression tests
  against reference forecasts (`tests/data/<model>_reference.*`, checked by `test_matches_reference`). A change that moves those numbers is a model change:
  open an issue first, explain the evidence, and update the reference files in a separate, clearly labelled commit.
- **No future information.** Every forecast may use only observations up to the issue time. New features need a
  test that changes data after the issue time and checks that the forecast does not move.
- **No silent behaviour.** Inputs the model cannot handle raise a clear error; rows the model could not forecast are
  flagged (`status`), never dropped or filled without a flag.
- Keep mandatory dependencies minimal. New dependencies need a strong reason.
- Add or update tests and the changelog with every pull request.

## Versions and deprecations

caramelab follows [semantic versioning](https://semver.org). Before 1.0, a minor release (0.x) may change the public
API, but only after a deprecation: the old behaviour keeps working for at least one minor release and emits a
`FutureWarning` naming its replacement. Changes to forecasts are listed in the changelog under their own heading.
The public API is what each model's `__all__` exports and what its README documents; names starting with an
underscore are private.

## Reporting bugs

Open an issue with a minimal example (a small synthetic series is ideal), the package version and your
Python, NumPy and pandas versions.
