"""Phase 0 engine substitution as a test (see phase0_engine_substitution.py for what it does and does not show).
Set XREFAUDIT_P0_LEGACY (folder with phase0.py and the v5-v8 scoring files), XREFAUDIT_P0_PROTOCOL,
XREFAUDIT_P0_INPUTS, XREFAUDIT_P0_REFS (folder with results_v5/v6/v7.json) and XREFAUDIT_P0_RESULTS
(results_phase0.json). Skipped when not set. About 6 minutes."""
import os
import subprocess
import sys

import pytest

import xrefaudit

ENV = ["XREFAUDIT_P0_LEGACY", "XREFAUDIT_P0_PROTOCOL", "XREFAUDIT_P0_INPUTS", "XREFAUDIT_P0_REFS", "XREFAUDIT_P0_RESULTS"]


@pytest.mark.skipif(not all(os.environ.get(k) for k in ENV), reason="Phase 0 data not available")
def test_phase0_engine_substitution(tmp_path):
    code, prot, inp, refs, res = (os.environ[k] for k in ENV)
    script = os.path.join(os.path.dirname(__file__), "phase0_engine_substitution.py")
    r = subprocess.run([sys.executable, script, code, prot, inp] +
                       [os.path.join(refs, f"results_v{v}.json") for v in (5, 6, 7)] + [res, str(tmp_path / "out")],
                       capture_output=True, text=True, cwd=tmp_path,
                       env={**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(xrefaudit.__file__))})
    print(r.stdout[-1500:], r.stderr[-1500:])
    assert r.returncode == 0
