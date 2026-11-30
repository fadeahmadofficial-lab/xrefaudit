# Contributing

Issues and pull requests are welcome. Before opening a pull request:

1. Run `python -m pytest -q` (about 7 minutes; `XREFAUDIT_FAST=1` skips the Monte Carlo tests).
2. Do not change the arithmetic or the order of random draws in `estimands`, `bootstrap`, `inference`,
   `transfer`, `readers` or `readerfloor` without a regression run: the Paper 3 results must still reproduce to
   within 1e-9 (`tests/run_full_suite.py`, needs the study data).
3. Files under `studies/` are locked study configurations; changes there need a new study version, not an edit.
