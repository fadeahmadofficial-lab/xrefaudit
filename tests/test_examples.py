"""The README quickstart runs end to end on simulated data and finds the planted transfer gap."""
import os
import subprocess
import sys

import xrefaudit

HERE = os.path.dirname(os.path.abspath(__file__))


def test_quickstart_runs():
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(xrefaudit.__file__)))
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "examples", "quickstart.py")],
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "TRANSFER GAP SHOWN" in r.stdout and "differs from the recorded SHA-256" in r.stdout
