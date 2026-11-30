"""Regression: the package reproduces Paper 3's Phase 2 results file (v9/results_phase2.json, SHA-256 9a88fb1d...)
from the 16 recorded model output files, to within 1e-9.

Data are not shipped (ISIC-derived model outputs). Point these environment variables at the recorded files:
  XREFAUDIT_P2_LOGITS    folder with p2_logits_{A0,A3}_seed{11..18}.npz and _info.json
  XREFAUDIT_P2_INPUTS    folder with the 6 recorded inputs (labels, pools, exclusion lists, arm hashes)
  XREFAUDIT_P2_EXPECTED  expected_sha.json (hashes typed from the training logs)
  XREFAUDIT_P2_RESULTS   results_phase2.json
The test is skipped when they are not set. Full B = 5,000 bootstrap: about 5 minutes."""
import json
import os

import pytest

from xrefaudit.integrity import compare_results, sha256_file
from xrefaudit.studies import paper3_phase2 as P2

RESULTS_SHA = "9a88fb1d96a33098a28ad839274c03ec778b869985792bed0f51e19770b9b5ca"
ENV = ["XREFAUDIT_P2_LOGITS", "XREFAUDIT_P2_INPUTS", "XREFAUDIT_P2_EXPECTED", "XREFAUDIT_P2_RESULTS"]
NOT_IN_PACKAGE = ("stop_check_3", "minutes", "numpy", "python")   # run metadata of the original scoring script


@pytest.mark.skipif(not all(os.environ.get(k) for k in ENV), reason="Phase 2 data not available")
def test_phase2_reproduces_results_file():
    logits, inputs, expected, results = (os.environ[k] for k in ENV)
    assert sha256_file(results) == RESULTS_SHA
    ref = json.load(open(results))
    got = json.loads(json.dumps(P2.score(logits, inputs, json.load(open(expected))), default=float))
    worst, bad = compare_results(got, ref, tol=1e-9, skip=NOT_IN_PACKAGE)
    print(f"Phase 2 regression: largest numeric difference {worst:.3e}; mismatches {len(bad)}")
    assert not bad, "\n".join(bad[:20])
    assert got["outcome"] == ["CONFIRMED", ""] and got["outcome_S17"] == ["CONFIRMED", ""]
