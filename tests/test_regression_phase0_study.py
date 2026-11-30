"""Regression: the Phase 0 study run entirely by the package (studies/paper3_phase0.py: loading, the multi-reference
bootstrap with reader resampling, the transfer gap, VC-t, Holm, rule 3 and the reader-floor partitions) reproduces
v9/results_phase0.json (123f15a5...) to within 1e-9, without importing any of Paper 3's legacy scoring files.
Reads XREFAUDIT_P0_PROTOCOL, _INPUTS, _REFS and _RESULTS (set by run_full_suite.py); skipped without them.
About 6 minutes."""
import os
import subprocess
import sys

import pytest

import xrefaudit

ENV = ["XREFAUDIT_P0_PROTOCOL", "XREFAUDIT_P0_INPUTS", "XREFAUDIT_P0_REFS", "XREFAUDIT_P0_RESULTS"]
RESULTS_SHA = "123f15a50ba412e96957cedba84e293eb90d482663808d5bb1357b3c11aad878"
CODE = r'''
import json, sys
from xrefaudit.integrity import compare_results, sha256_file
from xrefaudit.studies import paper3_phase0 as P0
prot, inp, refs, res, out = sys.argv[1:6]
assert sha256_file(res) == "%s"
got = json.loads(json.dumps(P0.score(prot, inp, *[f"{refs}/results_v{v}.json" for v in (5, 6, 7)]), default=float))
legacy = sorted(m for m in sys.modules if m.split(".")[0] in
                ("v5_lib_score", "v5_score_driver", "v5a_lib_extra", "v6_score_driver", "v7_score_driver", "v8_floor"))
worst, bad = compare_results(got, json.load(open(res)), tol=1e-9, skip=("minutes",))
print(f"Phase 0 study regression: largest numeric difference {worst:.3e}; mismatches {len(bad)}; legacy modules {legacy}")
for b in bad[:20]:
    print("  ", b)
json.dump(dict(worst=worst, mismatches=bad, legacy=legacy), open(out, "w"), indent=1)
sys.exit(1 if bad or legacy else 0)
''' % RESULTS_SHA


@pytest.mark.skipif(not all(os.environ.get(k) for k in ENV), reason="Phase 0 data not available")
def test_phase0_study_reproduces_results_file(tmp_path):
    prot, inp, refs, res = (os.environ[k] for k in ENV)
    # a fresh interpreter whose path holds only the package, so no legacy scoring file can be imported
    env = {k: v for k, v in os.environ.items() if k != "XREFAUDIT_P0_LEGACY"}
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(xrefaudit.__file__))
    r = subprocess.run([sys.executable, "-c", CODE, prot, inp, refs, res, str(tmp_path / "r.json")],
                       capture_output=True, text=True, cwd=tmp_path, env=env)
    print(r.stdout[-2000:], r.stderr[-2000:])
    assert r.returncode == 0
