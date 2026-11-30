"""XRefAudit quickstart: a complete transfer audit on simulated data. No private data; about 10-20 seconds.

Scenario: a concept-supervision change (arm C0f) is compared with a baseline (arm P1f) over 8 training seeds and
four architectures. Its effect is measured against two references of different provenance: an in-source reference
(labels from the same source as the training labels) and an independent one. Here a gain is planted in-source only,
so a transfer gap T = Delta_independent - Delta_in-source < 0 should be found.

Run:  python examples/quickstart.py
"""
import os
import tempfile

import numpy as np

from xrefaudit.bootstrap import bootstrap_references
from xrefaudit.estimands import set_mean
from xrefaudit.integrity import StopCheckFailed, check_files, sha256_file
from xrefaudit.simulate import synthetic_design
from xrefaudit.transfer import classify_family, gap_rule, transfer_gap

SEEDS = tuple(range(8))
ARMS = ("P1f", "C0f")
CONCEPTS = ["pigment_network", "streaks"]


def simulate_reference(rs, n_pos, n_neg, gain):
    """Scores S (n images, k model columns, C concepts), labels L (n, C), diagnosis d (n,), and the column index.
    One column per (seed, arm). C0f separates concept-positive images by `gain` more logit units than P1f."""
    d, L = synthetic_design(rs, n_pos, n_neg, len(CONCEPTS), prevalence=0.35)
    img = rs.randn(*L.shape)
    cols, blocks = [], []
    for arm in ARMS:
        g = gain if arm == "C0f" else 0.0
        u = 0.4 * rs.randn(*L.shape)
        for s in SEEDS:
            blocks.append((1.2 + g) * L + 0.7 * img + u + 0.6 * rs.randn(*L.shape))
            cols.append((s, arm))
    return np.stack(blocks, 1), L, d, {c: i for i, c in enumerate(cols)}


def delta_W(full, boot, col):
    """Per-seed W(C0f) - W(P1f), averaged over concepts, and its bootstrap seed means."""
    q = lambda M, arm: set_mean(M["within"][..., [col[(s, arm)] for s in SEEDS], :], range(len(CONCEPTS)))
    return q(full, "C0f") - q(full, "P1f"), np.nanmean(q(boot, "C0f") - q(boot, "P1f"), axis=1)


def main():
    rs = np.random.RandomState(1)
    family = {}
    for arch in ("A0", "A1", "A2", "A3"):
        S_src, L_src, d_src, col = simulate_reference(rs, 60, 105, gain=0.8)    # in-source: gain present
        S_ind, L_ind, d_ind, _ = simulate_reference(rs, 129, 113, gain=0.0)    # independent: no gain
        full, boot = bootstrap_references(
            [("independent", S_ind, L_ind, d_ind), ("in_source", S_src, L_src, d_src)],
            need=("within", "offset", "dce"), n_boot=200, seed=20261111, dce_idx=[0, 1])
        if arch == "A0":
            print("A0, independent reference, seed 0, arm C0f:")
            for q, name in (("within", "W  (within-naevus AUROC)"), ("offset", "O  (cross-class offset)"),
                            ("dce", "DCE (decision-level offset)")):
                print(f"  {name:28s} per concept: {np.round(full['independent'][q][col[(0, 'C0f')]], 3)}")
        fI, mI = delta_W(full["independent"], boot["independent"], col)
        fS, mS = delta_W(full["in_source"], boot["in_source"], col)
        family[f"T_{arch}"] = transfer_gap(fI, mI, fS, mS, delta=0.03)
    classify_family(family, primary=True)                       # Holm over the four architectures
    print("\nTransfer gap T = Delta_independent - Delta_in-source (VC-t 95% interval, Holm over 4):")
    for k, st in family.items():
        print(f"  {k}: {st['m']:+.3f} [{st['lo']:+.3f}, {st['hi']:+.3f}]  {st['class']} {st['detail']}")
    print("Rule (at least 3 of 4 EFFECT < 0):", gap_rule(family, list(family), 3)["outcome"])

    with tempfile.TemporaryDirectory() as tmp:                  # stop-check: one changed byte halts the audit
        p = os.path.join(tmp, "model_outputs.npz")
        np.savez(p, scores=S_ind)
        recorded = {"model_outputs.npz": sha256_file(p)}
        check_files(tmp, recorded)
        with open(p, "r+b") as fh:
            b = fh.read(1)
            fh.seek(0)
            fh.write(bytes([b[0] ^ 1]))
        try:
            check_files(tmp, recorded)
        except StopCheckFailed as e:
            print("\nStop-check after changing one byte:", e)


if __name__ == "__main__":
    main()
