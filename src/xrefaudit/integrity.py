"""Audit-integrity layer: file hashing and stop-checks that must pass before any result is computed.

A stop-check raises StopCheckFailed with a message saying which file or field differs; nothing is computed after a
failure. These are the checks Paper 3 ran before scoring (Phase 2 protocol section 8):
  1. every model output file equals the SHA-256 printed in its training log;
  2. every training record (info file) names the recorded arm hashes;
  3. the scorer reproduces earlier locked results (see tests/);
  4. every model was trained under the approved protocol and deviations files.
"""
import hashlib
import json
import os


class StopCheckFailed(RuntimeError):
    pass


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def combined_sha256(hashes):
    """SHA-256 of the per-file hashes, each followed by a newline, in the given order."""
    return hashlib.sha256("".join(h + "\n" for h in hashes).encode()).hexdigest()


def check_files(folder, expected, label="file"):
    """expected: {file name: SHA-256}. Returns {name: SHA-256}; raises on the first difference or missing file."""
    got = {}
    for name, want in expected.items():
        p = os.path.join(folder, name)
        if not os.path.isfile(p):
            raise StopCheckFailed(f"{label} {name} is missing.")
        got[name] = sha256_file(p)
        if got[name] != want:
            raise StopCheckFailed(f"{label} {name} differs from the recorded SHA-256.")
    return got


def check_training_record(info, approved, recorded_pools, arm_hashes, arms, name=""):
    """info: one training record (*_info.json content). approved: (protocol SHA-256, deviations SHA-256).
    recorded_pools: {pool name: (exclusion-list SHA-256, pool SHA-256)}. arm_hashes: {arm: SHA-256}."""
    if (info["protocol_sha256"], info["deviations_sha256"]) != tuple(approved):
        raise StopCheckFailed(f"Stop-check 4: {name} was trained under another protocol or deviations file.")
    for k, v in info["eval_pools"].items():
        if (v["exclusion_sha256"], v["pool_sha256"]) != tuple(recorded_pools[k]):
            raise StopCheckFailed(f"Stop-check 1: {name} exclusion list or pool differs from the recorded one ({k}).")
    if info.get("smoke_test"):
        raise StopCheckFailed(f"Stop: {name} is a smoke-test output.")
    for a in arms:
        if info["per_arm"][a]["arm_sha256"] != arm_hashes[a]:
            raise StopCheckFailed(f"Stop-check 2: {name} {a} arm hash differs from the recorded arm hashes.")


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def compare_results(got, ref, tol=1e-9, path="", skip=()):
    """Compares two result trees (dicts / lists / numbers / strings). Numbers within tol (absolute), everything
    else exactly. Returns (largest numeric difference, list of mismatch descriptions). Keys in skip are ignored at
    the top level; a key present in one tree only is a mismatch."""
    worst, bad = 0.0, []

    def walk(a, b, p):
        nonlocal worst
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if p == "" and k in skip:
                    continue
                if k not in a or k not in b:
                    bad.append(f"{p}/{k}: present in {'reference' if k in b else 'result'} only")
                else:
                    walk(a[k], b[k], f"{p}/{k}")
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                bad.append(f"{p}: length {len(a)} vs {len(b)}")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    walk(x, y, f"{p}[{i}]")
        elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
            if a != b:
                bad.append(f"{p}: {a!r} vs {b!r}")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            fa, fb = float(a), float(b)
            if fa != fa or fb != fb:
                if not (fa != fa and fb != fb):
                    bad.append(f"{p}: NaN in one only")
                return
            dlt = abs(fa - fb)
            worst = max(worst, dlt)
            if dlt > tol:
                bad.append(f"{p}: {a!r} vs {b!r} (difference {dlt:.3e})")
        else:
            bad.append(f"{p}: type {type(a).__name__} vs {type(b).__name__}")

    walk(got, ref, path)
    return worst, bad
