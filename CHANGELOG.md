# Changelog

## 0.2.0 (release)
- First release. Contents as in the 0.2.0.dev0 entries below, plus the CI fix (no Python 3.9 job on the Ubuntu
  26.04 runner; numpy 1.22.4 tested on Windows with Python 3.9). No change to any computation since 0.2.0.dev0.

## 0.2.0.dev0, continued (30 Nov 2026)
- Phase 0 study: input stop-check (44 input files, 3 earlier results files) before anything is read.
- New `planner` (power planner) and `leakage` (leakage-audit module), with `tests/test_planner.py` and
  `tests/test_leakage.py`.

## 0.2.0.dev0 (30 Nov 2026)
- Phase 0 runs entirely in the package: `readers` (reader resampling), `bootstrap.bootstrap_references` and
  `stratified_weights`, `readerfloor` (read partitions, reliability matching, weighted offsets and DCE),
  `studies/paper3_phase0_data` (loading and stop-checks). Bit-identical to the legacy path at B = 40 and 400.
- `tests/test_readers_floor.py` (12 unit tests), `tests/test_validity.py` (interval coverage, TOST level, Holm
  familywise error, classification, seed-stability boundary, stop-checks, pipeline transfer-gap tests),
  `examples/quickstart.py` and its test, CI workflow, CITATION.cff.

## 0.1.0.dev0 (30 Nov 2026)
- First public commit: estimands, bootstrap, VC-t inference, contrasts, transfer gap, decision rule, integrity
  checks, simulator; Paper 3 Phase 0 and Phase 2 study configurations with regression tests.
