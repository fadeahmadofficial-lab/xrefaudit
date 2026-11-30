"""XRefAudit: cross-reference transfer audit with an audit-integrity layer (Paper 3, working name).

Modules:
  estimands   W (within-class AUROC), O (cross-class offset), DCE (decision-level offset)
  bootstrap   image bootstrap stratified by diagnosis; several references from one stream; count weights
  readers     multi-reader references: consensus share, majority labels, reader resampling
  readerfloor reader-floor analysis: read partitions, reliability matching, weighted offsets and DCE
  inference   VC-t interval, Holm, classification (NEGLIGIBLE / EFFECT / INCONCLUSIVE)
  transfer    cross-reference transfer gap T and the gap rule
  contrasts   linear contrasts across models (differences, dose-response slopes) and their evaluation
  decision    locked decision rules
  integrity   hashing and stop-checks
  planner     power planner: MDE, power, P(NEGLIGIBLE), images needed, from variance components
  leakage     leakage audit: identifier linkage, retrieval, blinded sheets, reader agreement, exclusion lists
  studies     locked study configurations (Paper 3 phases), each with a regression test
"""
__version__ = "0.2.0.dev0"
