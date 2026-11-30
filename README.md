# XRefAudit (working name, version 0.2.0.dev0)

Cross-reference transfer audit for concept-based clinical AI models, with an audit-integrity layer. Built for
Paper 3 (Fade Hafez Ahmad, SRMIST). Not released yet. Licence: MIT (see LICENSE).

## What is here

| Module | Contents |
|---|---|
| `estimands` | W (within-class AUROC), O (cross-class offset), DCE (decision-level offset); tie-aware, vectorised |
| `bootstrap` | image bootstrap stratified by diagnosis (float32 replicates, fixed RandomState stream); several references drawn from one stream, with optional reader resampling; the bootstrap as count weights |
| `readers` | multi-reader references: per-image reads, consensus share, majority labels (ties undefined), reader resampling |
| `readerfloor` | reader-floor analysis: random splits of each image's reads into a reference and a score part, reliability-matched model scores (isotonic + binomial), exact weighted offsets and DCE |
| `inference` | VC-t interval (image + seed variance, Satterthwaite df), Holm, NEGLIGIBLE / EFFECT / INCONCLUSIVE, seed-stability flag (fraction, default 6 of 8) |
| `contrasts` | linear contrasts across models (differences, least-squares dose-response slopes) and their evaluation |
| `transfer` | the cross-reference transfer gap T = Delta_independent - Delta_in-source (independent references: image variances add), its family classification and the gap rule |
| `decision` | the locked replication rule (CONFIRMED / CONFIRMED-SMALL / PARTIAL / NOT CONFIRMED) |
| `integrity` | SHA-256 stop-checks (inputs, model outputs, training records), result-tree comparison |
| `simulate` | the calibrated simulator used by the synthetic tests (and later the power planner) |
| `studies/paper3_phase2` | Paper 3 Phase 2 as a locked study configuration |
| `studies/paper3_phase0` | Paper 3 Phase 0 (transfer gap) as a locked study configuration; inputs loaded and checked by `studies/paper3_phase0_data` |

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
- `test_regression_phase0_study.py`: the Phase 0 study run entirely by the package (loading, multi-reference
  bootstrap with reader resampling, transfer gap, reader-floor partitions) reproduces `results_phase0.json` to
  within 1e-9 and imports none of the legacy scoring files.
- `test_readers_floor.py`: reader resampling draws, the multi-reference bootstrap against the single-reference one,
  count weights against the draws, isotonic fit, score distributions, point-mass offsets against the O estimand,
  DCE by hand, read partitions, input checks.
- `run_full_suite.py`: finds the regression data by SHA-256 under the Paper 3 folder and runs everything.

Data (ISIC- and Derm7pt-derived model outputs) are not shipped.

The package ships no third-party code; its only dependency, numpy, is installed separately (BSD licence).
The data are not covered by this licence and are not distributed: ISIC images and labels, Derm7pt (CC BY-NC-ND,
no redistribution) and model outputs derived from them.
