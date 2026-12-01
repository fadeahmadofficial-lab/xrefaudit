# XRefAudit (version 0.2.0)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24706713.svg)](https://doi.org/10.5281/zenodo.24706713)

Cross-reference transfer audit for concept-based clinical AI models, with an audit-integrity layer.

A change to concept supervision (new labels, corrected labels, a new loss) is usually evaluated against labels
from the same source that supplied the training labels. XRefAudit asks whether the gain holds against a reference
of different provenance, with intervals that combine image and training-seed variance, decision rules fixed in
advance, and stop-checks that refuse to report a result when an input differs from its recorded hash.

Pure Python + numpy (no scipy). Python 3.9 or later; tested with numpy 1.22 to 2.5. Licence: MIT.

## Quickstart (simulated data, no downloads, a few seconds)

```
pip install -e .
python examples/quickstart.py
```

It simulates four architectures x 8 seeds x two arms, an in-source reference (165 images) with a planted gain and
an independent reference (242 images) without one, then computes W, O and DCE, the transfer gap T with its VC-t
interval and Holm-adjusted class, the gap rule, and a stop-check failing on one changed byte. Expected ending:

```
Rule (at least 3 of 4 EFFECT < 0): TRANSFER GAP SHOWN
Stop-check after changing one byte: file model_outputs.npz differs from the recorded SHA-256.
```

## General API

| Module | Contents |
|---|---|
| `estimands` | W (within-class AUROC), O (cross-class offset), DCE (decision-level offset); tie-aware, vectorised over model columns |
| `bootstrap` | image bootstrap stratified by diagnosis (float32 replicates, one RandomState stream); several references from one stream with optional reader resampling (`bootstrap_references`); the bootstrap as count weights |
| `readers` | multi-reader references: consensus share, majority labels (ties undefined), reader resampling |
| `readerfloor` | reader-floor analysis: random splits of each image's reads, reliability-matched model scores (isotonic + binomial), exact weighted offsets and DCE |
| `inference` | VC-t interval (image + seed variance, Satterthwaite df), TOST equivalence, Holm, NEGLIGIBLE / EFFECT / INCONCLUSIVE, seed-stability flag (default 6 of 8) |
| `contrasts` | linear contrasts across models (differences, least-squares dose-response slopes) and their evaluation |
| `transfer` | transfer gap T = Delta_independent - Delta_in-source for disjoint references (image variances add), family classification, gap rule |
| `decision` | replication rule (CONFIRMED / CONFIRMED-SMALL / PARTIAL / NOT CONFIRMED) |
| `integrity` | SHA-256 stop-checks (inputs, model outputs, training records), result-tree comparison |
| `simulate` | calibrated simulator for synthetic tests |
| `planner` | power planner: from pilot variance components, the standard error, minimum detectable effect, power and P(NEGLIGIBLE) for given seeds and images, and the image scale needed before NEGLIGIBLE becomes attainable |
| `leakage` | leakage audit: identifier linkage, nearest-neighbour candidates from precomputed embeddings, blinded judging sheets, two-reader agreement (percent, kappa, PABAK, prevalence and bias indices, bootstrap intervals), comparison of exclusion lists for the AI-influence sensitivity analysis |

Not in this version: computing image embeddings (done outside the package, e.g. with DINOv2 on a GPU), and plan and
report objects.

### Input schema

All functions take numpy arrays; nothing is read from disk except by the study configurations.

| Array | Shape | Meaning |
|---|---|---|
| `S` | (n images, k model columns, C concepts) | concept scores (logits or any monotone score); one column per (seed, architecture, arm) |
| `L` | (n, C) | reference concept labels: 1 present, 0 absent, NaN undefined (e.g. reader tie) |
| `d` | (n,) | diagnosis: 1 positive class (melanoma), 0 negative class (naevus) |
| reads | list of (n_i, C) arrays | multi-reader references: one row per read, values 0/1 |
| per-seed contrast | (S,) | a contrast's value on the full reference, one per training seed |
| bootstrap seed means | (B,) | the same contrast averaged over seeds, per bootstrap replicate |

A reference is one tuple `(name, S, L, d)` with its own images; references passed to `transfer_gap` must not share
images (see Limits). The column order of `S` is the caller's; a dictionary `{(seed, arch, arm): column}` is the
usual index. Concepts are column indices.

### Limits

- `transfer_gap` adds the two references' image variances. That is correct for disjoint image sets resampled
  independently; with shared images the covariance must be included (`tests/test_validity.py` shows the effect).
- VC-t treats the bootstrap image variance and the seed variance as additive and independent.
- NEGLIGIBLE needs the TOST to pass at the stated margin; with a few hundred images per reference this is rarely
  possible at delta = 0.03 (the pipeline test reports 0 of 60 true-zero gaps classified NEGLIGIBLE).

## Study configurations (Paper 3)

| Module | Contents |
|---|---|
| `studies/paper3_phase0` (+ `_data`) | Phase 0: transfer gap between the training atlas's labels and blinded multi-reader reads, four architectures |
| `studies/paper3_phase2` | Phase 2: dose-response of O against the naevus concept-label rate, ISIC 2018 Task 2 |

These are locked: they reproduce the recorded results files and are changed only by a new study version.

## Tests

```
pip install -e .[test]
pytest -q                      # everything that needs no data (about 7 minutes)
XREFAUDIT_FAST=1 pytest -q     # skips the Monte Carlo tests (seconds)
```

- `test_unit.py`: t distribution, Holm, classification, VC-t, slope weights, AUROC with ties, rank invariance of
  W, O and DCE, undefined strata, the replication rule, stop-checks, result comparison.
- `test_readers_floor.py`: reader resampling, multi-reference bootstrap, count weights, isotonic fit, score
  distributions, point-mass offsets against the O estimand, DCE by hand, read partitions, input checks.
- `test_validity.py`: VC-t and transfer-gap interval coverage (with image and seed variance), TOST level at the
  margin, Holm familywise error under a global null, classification rates, seed-stability boundary, one-byte
  stop-checks, and pipeline tests of a planted and a zero transfer gap.
- `test_synthetic.py`: planted dose-response found (both signs); null false-positive rate within the binomial bound.
- `test_planner.py`: predicted power and P(NEGLIGIBLE) against simulation, and the 1/n image-variance assumption
  checked on simulated W-based transfer gaps at n and 2n images.
- `test_leakage.py`: agreement statistics by hand and reproducing Paper 3's recorded figures (93.05%, kappa 0.249,
  PABAK 0.861 from the recorded 2 x 2 table), planted-duplicate retrieval, blinded sheets, exclusion lists.
- `test_examples.py`: the quickstart.
- Regression (need the study data; skipped otherwise): `test_regression_phase2.py` and
  `test_regression_phase0_study.py` reproduce `results_phase2.json` (9a88fb1d...) and `results_phase0.json`
  (123f15a5...) to within 1e-9 through package code only; `test_regression_phase0.py` checks the original Phase 0
  scripts with this package's statistics substituted. `run_full_suite.py` finds the data by SHA-256 and runs all.

## Data

No data are shipped. The study data are not covered by this licence: ISIC images and labels, Derm7pt (CC BY-NC-ND,
no redistribution), Derma-XAI (CC BY 4.0), EASY (ISIC Archive) and the model outputs derived from them.

## Citation

Version 0.2.0 (the version used in the Paper 3 case studies) is archived on Zenodo:
https://doi.org/10.5281/zenodo.24706713. All versions: https://doi.org/10.5281/zenodo.24706712.
See CITATION.cff for the full citation.
