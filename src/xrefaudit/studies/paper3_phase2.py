"""Paper 3, v9 Phase 2 as an XRefAudit study (protocol DRAFT 4, SHA-256 3a1c4285...; deviations c129f63e...).

Label-composition dose-response on ISIC 2018 Task 2 (concept presence). Two architectures (A0, A3) x 8 seeds x 7 arms;
the naevus concept-target rate is set to lambda x the observed rate in arms R0, R50, R100, R150 (lambda 0, 0.5, 1, 1.5).
Primary: the least-squares slope of O over K2 = (PN_atyp, DaG_irr) against lambda, Holm over the two architectures,
then the replication rule. Secondaries, the histopathology subset and Deviation 3's S17 pool as in the protocol.

score() reproduces v9/results_phase2.json (9a88fb1d...) to within 1e-9; see tests/test_regression_phase2.py.
"""
import csv
import os
import time

import numpy as np

from .. import integrity as I
from ..bootstrap import BOOT_SEED, N_BOOT, bootstrap
from ..contrasts import contrast, diff_terms, evaluate, slope_terms, slope_weights
from ..decision import replication_rule

PROTOCOL_SHA = "3a1c42853172be97f22ce6b3621d259b062ae14f7f92cf1f21805fcf7b4dcc6a"
DEVIATIONS_SHA = "c129f63e4279581f0456693bd7e7f87ca4dfe2881231a767f6484e2b26ea0b84"
RECORDED_INPUTS = {"exclude_eval_p2.txt": "16b0169995d31f014ae157c8badc241525d6be38bcebf5097e7a1e291ede1f63",
                   "eval_pool_final_p2.csv": "b0aa42edfcad97d2722b7280c2f4815e3c53402eae244ae7ba0f04e35f817cb4",
                   "exclude_eval_p2_s17.txt": "ab86d9de624b1ed555cb786f19ceea29381be66a2f4b3dcf60da75fe7a6f86bf",
                   "eval_pool_final_p2_s17.csv": "4aae270ed3c8c724e96b73fd7b42b5c5c6c1093ab9dce0e9b1760e1a84848f57",
                   "p2_eval_labels.csv": "a60ca075e0f5f32b4e43b1e453e6b428140109b2f452866dd1efbebae362857d",
                   "p2_arm_hashes.json": "8ba8541d134596f60d00168387c7c133ed2d935cb33998b52bea69c690203f93"}
POOL_FILES = {"primary": ("exclude_eval_p2.txt", "eval_pool_final_p2.csv"),
              "S17": ("exclude_eval_p2_s17.txt", "eval_pool_final_p2_s17.csv")}

# model output columns (the v5 concept layout); only three slots carry Task 2 labels
CONCEPTS = ["STR_irr", "DaG_irr", "PIG_irr", "RS", "PN_atyp", "VS_atyp"]
CIDX = {c: j for j, c in enumerate(CONCEPTS)}
SLOT = {"PN": "PN_atyp", "GL": "DaG_irr", "NN": "STR_irr"}
LABELLED = ["STR_irr", "DaG_irr", "PN_atyp"]       # DCE computed for these (v5's K)
K2 = ["PN_atyp", "DaG_irr"]
ARCHS = ("A0", "A3")
SEEDS = (11, 12, 13, 14, 15, 16, 17, 18)
ARMS = ["MASK", "TRUE", "R0", "R50", "R100", "R150", "DROP"]
LAM = {"R0": 0.0, "R50": 0.5, "R100": 1.0, "R150": 1.5}
SLOPE_W = slope_weights(LAM)
DELTA = {"O": 0.03, "W": 0.03, "DCE": 0.05}
assert SLOPE_W == {"R0": -0.75 / 1.25, "R50": -0.25 / 1.25, "R100": 0.25 / 1.25, "R150": 0.75 / 1.25}


def C(q, terms, concepts=K2, **kw):
    return contrast(q, terms, concepts, default_delta=DELTA, **kw)


def primary_specs(archs=ARCHS):
    return {f"P2T_{A}": C("O", slope_terms(A, SLOPE_W), fam="P2-T", prediction="> 0", group="primary") for A in archs}


def secondary_specs(archs=ARCHS):
    S = {}
    for A in archs:
        S[f"Dlow_{A}"] = C("O", diff_terms(A, "R0", "R100"), prediction="< 0", group="O dose contrasts")
        S[f"Dhigh_{A}"] = C("O", diff_terms(A, "R150", "R100"), prediction="> 0", group="O dose contrasts")
        S[f"SoftSlope_{A}"] = C("O", diff_terms(A, "R150", "R50"), prediction="> 0", group="O dose contrasts")
        S[f"O_TRUE-R100_{A}"] = C("O", diff_terms(A, "TRUE", "R100"), prediction="NEGLIGIBLE", group="O other")
        S[f"O_DROP-R50_{A}"] = C("O", diff_terms(A, "DROP", "R50"), prediction="NEGLIGIBLE", group="O other")
        S[f"O_MASK-R100_{A}"] = C("O", diff_terms(A, "MASK", "R100"), prediction="none", group="O other")
        S[f"W_TRUE-R100_{A}"] = C("W", diff_terms(A, "TRUE", "R100"), prediction="none", group="W_E")
        S[f"W_TRUE-MASK_{A}"] = C("W", diff_terms(A, "TRUE", "MASK"), prediction="none", group="W_E")
        S[f"DCE_R0-R100_{A}"] = C("DCE", diff_terms(A, "R0", "R100"), prediction="none", group="DCE (v7)")
        S[f"DCE_R150-R100_{A}"] = C("DCE", diff_terms(A, "R150", "R100"), prediction="none", group="DCE (v7)")
        for c in ("PN", "GL", "NN"):
            S[f"P2T_{c}_{A}"] = C("O", slope_terms(A, SLOPE_W), concepts=[SLOT[c]],
                                  prediction="> 0" if c != "NN" else "none",
                                  group="per-concept P2-T" if c != "NN" else "negative network")
    return S


# ---------------------------------------------------------------- inputs
def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_eval(labels_csv, pool_csvs):
    rows = _read_csv(labels_csv)
    ids = [r["isic_id"] for r in rows]
    if not all(r["cls"] in ("naevus", "melanoma") for r in rows):
        raise ValueError("labels: class other than naevus / melanoma")
    d = np.array([1 if r["cls"] == "melanoma" else 0 for r in rows])
    L = np.full((len(rows), len(CONCEPTS)), np.nan)
    for c, slot in SLOT.items():
        L[:, CIDX[slot]] = [float(int(r[c])) for r in rows]
    pos = {i: k for k, i in enumerate(ids)}
    pools, meta = {}, {}
    for name, p in pool_csvs.items():
        pr = _read_csv(p)
        idx = np.array([pos[r["isic_id"]] for r in pr])
        if not (np.diff(idx) > 0).all():
            raise ValueError(f"{name}: pool not in evaluation order")
        pools[name], meta[name] = idx, pr
    return ids, d, L, pools, meta


def load_logits(folder, ids, expected_sha):
    LOG, hashes = {}, {}
    for A in ARCHS:
        for s in SEEDS:
            name = f"p2_logits_{A}_seed{s}.npz"
            p = os.path.join(folder, name)
            hashes[name] = I.sha256_file(p)
            if expected_sha[name] != hashes[name]:
                raise I.StopCheckFailed(f"Stop-check 1: {name} differs from the hash printed in the training log.")
            z = np.load(p, allow_pickle=False)
            if [str(x) for x in z["ids|eval"]] != list(ids):
                raise I.StopCheckFailed(f"{name}: evaluation ids differ from p2_eval_labels.csv")
            for a in ARMS:
                v = np.asarray(z[f"{a}|eval"], float)
                if v.shape != (len(ids), len(CONCEPTS)) or not np.isfinite(v).all():
                    raise I.StopCheckFailed(f"{name}: {a} logits have shape {v.shape} or non-finite values")
                LOG[(s, A, a)] = v
    return LOG, hashes


def score_matrix(LOG, cols, rows):
    return np.stack([LOG[c][rows] for c in cols], 1).astype(float)


# ---------------------------------------------------------------- analysis
def run(LOG, d, L, pools, histo_rows, n_boot=N_BOOT, log=print):
    out = dict(settings=dict(n_boot=n_boot, boot_seed=BOOT_SEED, delta=DELTA["O"], delta_D=DELTA["DCE"],
                             seeds=list(SEEDS)))
    dce_idx = [CIDX[c] for c in LABELLED]
    ev = lambda f, b, col, specs, fams: evaluate(f, b, col, specs, fams, SEEDS, CIDX)
    colsA = [(s, A, a) for A in ARCHS for a in ARMS for s in SEEDS]
    col = {c: i for i, c in enumerate(colsA)}
    colsR = [(s, A, a) for A in ARCHS for a in LAM for s in SEEDS]
    colR = {c: i for i, c in enumerate(colsR)}
    rows = pools["primary"]
    t0 = time.time()
    full, boot = bootstrap(score_matrix(LOG, colsA, rows), L[rows], d[rows], {"offset", "within", "dce"}, n_boot,
                           dce_idx=dce_idx, log_every=500, log=log)
    prim = ev(full, boot, col, primary_specs(), {"P2-T": [f"P2T_{A}" for A in ARCHS]})
    out["pools"] = {k: dict(n=int(len(v)), melanomas=int(d[v].sum()), naevi=int((d[v] == 0).sum()))
                    for k, v in {**pools, "histopathology": histo_rows}.items()}
    out["primary_P2T"] = prim
    out["outcome"] = replication_rule(prim, ARCHS)
    out["secondary"] = ev(full, boot, col, secondary_specs(), {})
    log(f"   primary pool done ({time.time() - t0:.0f} s)")
    fH, bH = bootstrap(score_matrix(LOG, colsR, histo_rows), L[histo_rows], d[histo_rows], {"offset"}, n_boot)
    hs = {f"P2T_histo_{A}": C("O", slope_terms(A, SLOPE_W), prediction="> 0", group="sensitivity: histopathology")
          for A in ARCHS}
    out["sensitivity_histopathology"] = ev(fH, bH, colR, hs, {})
    r17 = pools["S17"]
    f17, b17 = bootstrap(score_matrix(LOG, colsR, r17), L[r17], d[r17], {"offset"}, n_boot)
    s17 = {f"P2T_S17_{A}": C("O", slope_terms(A, SLOPE_W), fam="P2-T S17", prediction="> 0",
                             group="Deviation 3: S17") for A in ARCHS}
    out["sensitivity_S17"] = ev(f17, b17, colR, s17, {"P2-T S17": list(s17)})
    out["outcome_S17"] = replication_rule(out["sensitivity_S17"], ARCHS, key="P2T_S17_{A}")
    return out


def score(logits_dir, inputs_dir, expected_sha, n_boot=N_BOOT, log=print):
    """Stop-checks 1, 2 and 4, then the Phase 2 analysis. Stop-check 3 (reproduction of earlier results) is the
    regression test suite. expected_sha: {npz name: SHA-256 printed in the training logs}."""
    I.check_files(inputs_dir, RECORDED_INPUTS, "input")
    log("Inputs (labels, pools, exclusion lists, arm hashes): equal the recorded SHA-256")
    arm_rec = I.load_json(os.path.join(inputs_dir, "p2_arm_hashes.json"))
    pools_rec = {k: (RECORDED_INPUTS[e], RECORDED_INPUTS[p]) for k, (e, p) in POOL_FILES.items()}
    for A in ARCHS:
        for s in SEEDS:
            stem = f"p2_logits_{A}_seed{s}"
            info = I.load_json(os.path.join(logits_dir, stem + "_info.json"))
            I.check_training_record(info, (PROTOCOL_SHA, DEVIATIONS_SHA), pools_rec,
                                    arm_rec["seeds"][str(s)]["arm_sha256"], ARMS, stem)
    pools = {k: os.path.join(inputs_dir, p) for k, (_, p) in POOL_FILES.items()}
    ids, d, L, rows, meta = load_eval(os.path.join(inputs_dir, "p2_eval_labels.csv"), pools)
    LOG, hashes = load_logits(logits_dir, ids, expected_sha)
    log(f"Stop-checks 1, 2, 4: PASS ({len(hashes)} model output files)")
    histo = rows["primary"][[r["diagnosis_confirm_type"] == "histopathology" for r in meta["primary"]]]
    out = run(LOG, d, L, rows, histo, n_boot, log=log)
    out.update(protocol_sha256=PROTOCOL_SHA, deviations_sha256=DEVIATIONS_SHA, logits_sha256=hashes)
    return out
