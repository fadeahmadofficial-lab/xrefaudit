# XRefAudit (working name, version 0.1.0.dev0)

Cross-reference transfer audit for concept-based clinical AI models, with an audit-integrity layer. Built for
Paper 3 (Fade Hafez Ahmad, SRMIST). Not released yet. Licence: MIT (see LICENSE).

## What is here

| Module | Contents |
|---|---|
| `estimands` | W (within-class AUROC), O (cross-class offset), DCE (decision-level offset); tie-aware, vectorised |
| `bootstrap` | image bootstrap stratified by diagnosis (float32 replicates, fixed RandomState stream) |
| `inference` | VC-t interval (image + seed variance, Satterthwaite df), Holm, NEGLIGIBLE / EFFECT / INCONCLUSIVE, seed-stability flag (fraction, default 6 of 8) |
| `contrasts` | linear contrasts across models (differences, least-squares dose-response slopes) and their evaluation |
| `transfer` | the cross-reference transfer gap T = Delta_independent - Delta_in-source (independent references: image variances add), its family classification and the gap rule |
| `decision` | the locked replication rule (CONFIRMED / CONFIRMED-SMALL / PARTIAL / NOT CONFIRMED) |
| `integrity` | SHA-256 stop-checks (inputs, model outputs, training records), result-tree comparison |
| `simulate` | the calibrated simulator used by the synthetic tests (and later the power planner) |
| `studies/paper3_phase2` | Paper 3 Phase 2 as a locked study configuration |
| `studies/paper3_phase0` | Paper 3 Phase 0 (transfer gap); data loading and the multi-reference bootstrap still come from the legacy v6-v8 files |

Pure Python + numpy (no scipy), so the same code runs on Kaggle and on a laptop.

## Tests

```
pip install -e .[test]
pytest -q                      # unit + synthetic tests; the two regression tests skip without data
XREFAUDIT_FAST=1 pytest -q     # unit tests only (seconds)
```

- `test_unit.py`: t distribution against known quantiles, Holm by hand, classification order, VC-t formula, slope
  weights against least squares, AUROC with ties by hand, rank invariance of W, O and DCE (with ties and missing
  labels), undefined strata, the replication rule on constructed cases, stop-checks, result comparison.
- `test_synthetic.py`: planted dose-response found (both signs), null false-positive rate within the binomial bound.
- `test_regression_phase2.py`: reproduces `results_phase2.json` (9a88fb1d...) to within 1e-9 from the 16 recorded
  model output files (needs the data; see the file).
- `test_regression_phase0.py`: runs the locked Phase 0 scorer with every shared statistical function replaced by
  this package's, and reproduces `results_phase0.json` (123f15a5...) to within 1e-9.
- `test_regression_phase0_study.py`: the package's transfer-gap module run as the Phase 0 study reproduces
  `results_phase0.json` to within 1e-9. Not yet ported: Phase 0 data loading, the multi-reference bootstrap with
  reader resampling (v6/v7) and the reader-floor partitions (v8); these still run from the legacy files.
- `run_full_suite.py`: finds the regression data by SHA-256 under the Paper 3 folder and runs everything.

Data (ISIC- and Derm7pt-derived model outputs) are not shipped.

The package ships no third-party code; its only dependency, numpy, is installed separately (BSD licence).
The data are not covered by this licence and are not distributed: ISIC images and labels, Derm7pt (CC BY-NC-ND,
no redistribution) and model outputs derived from them.
