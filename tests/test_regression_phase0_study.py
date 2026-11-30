"""Regression: the package's transfer-gap module, run as the Phase 0 study (studies/paper3_phase0.py), reproduces
v9/results_phase0.json (123f15a5...) to within 1e-9. Uses the same environment variables as
test_regression_phase0.py and is skipped without them. About 6 minutes.
The legacy v6/v7/v8 files still provide data loading and the bootstrap; see the study module's docstring."""
import json
import os
import subprocess
import sys

import pytest

import xrefaudit

ENV = ["XREFAUDIT_P0_LEGACY", "XREFAUDIT_P0_PROTOCOL", "XREFAUDIT_P0_INPUTS", "XREFAUDIT_P0_REFS", "XREFAUDIT_P0_RESULTS"]
RESULTS_SHA = "123f15a50ba412e96957cedba84e293eb90d482663808d5bb1357b3c11aad878"
CODE = r'''
import json, sys
from xrefaudit.integrity import compare_results, sha256_file
from xrefaudit.studies import paper3_phase0 as P0
legacy, prot, inp, refs, res, out = sys.argv[1:7]
assert sha256_file(res) == "%s"
got = json.loads(json.dumps(P0.score(legacy, prot, inp, *[f"{refs}/results_v{v}.json" for v in (5, 6, 7)]), default=float))
worst, bad = compare_results(got, json.load(open(res)), tol=1e-9, skip=("minutes",))
print(f"Phase 0 study regression: largest numeric difference {worst:.3e}; mismatches {len(bad)}")
for b in bad[:20]:
    print("  ", b)
json.dump(dict(worst=worst, mismatches=bad), open(out, "w"), indent=1)
sys.exit(1 if bad else 0)
''' % RESULTS_SHA


@pytest.mark.skipif(not all(os.environ.get(k) for k in ENV), reason="Phase 0 data not available")
def test_phase0_study_reproduces_results_file(tmp_path):
    legacy, prot, inp, refs, res = (os.environ[k] for k in ENV)
    # a fresh interpreter, so that the legacy modules imported here are not shared with other tests
    r = subprocess.run([sys.executable, "-c", CODE, legacy, prot, inp, refs, res, str(tmp_path / "r.json")],
                       capture_output=True, text=True, cwd=tmp_path,
                       env={**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(xrefaudit.__file__))})
    print(r.stdout[-2000:], r.stderr[-2000:])
    assert r.returncode == 0
