# Security policy

## Supported versions

Only the latest released version of `caramelab` receives fixes.

## Reporting a vulnerability

Please report security problems privately through GitHub's **private vulnerability reporting**
(the "Report a vulnerability" button on the repository's *Security* tab). Do not open a public issue.
You should receive an answer within 14 days.

## Notes on safe use

- `caramelab` never uses `pickle`. Saved models are a directory of JSON files and a NumPy `.npz` archive,
  loaded with `allow_pickle=False`, so loading a model file cannot execute code.
- The package makes no network calls.
