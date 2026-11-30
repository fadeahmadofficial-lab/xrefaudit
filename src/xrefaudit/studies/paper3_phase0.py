"""Paper 3, v9 Phase 0 as an XRefAudit study (protocol DRAFT 3, SHA-256 5467878d...; Deviation 3: TOL 1e-9).

Primary P0-T: T = Delta_EASY - Delta_D7CAL, Delta = W_E(C0f) - W_E(P1f) averaged over K, for architectures A0-A3;
EASY is the blinded multi-reader consensus (independent), D7CAL the training atlas's own labels (in-source).
Holm over the 4; rule 3: TRANSFER GAP SHOWN when at least 3 of 4 are EFFECT < 0.

Everything runs in the package: data loading and checks (paper3_phase0_data), the multi-reference image bootstrap
with EASY reader resampling (bootstrap.bootstrap_references with readers.resampled_labels), the transfer gap,
VC-t, Holm, classification and rule 3 (transfer, inference), and the reader-floor partitions of Secondary 3
(readerfloor). score() reproduces v9/results_phase0.json (123f15a5...) to within 1e-9; see
tests/test_regression_phase0_study.py. Until version 0.1, loading, the bootstrap and the partitions ran from
Paper 3's v6-v8 scoring files; tests/test_regression_phase0.py still checks those files with this package's
statistics substituted.
"""
import hashlib
import json
import time

import numpy as np

from ..bootstrap import bootstrap_references, stratified_weights
from ..estimands import set_mean
from ..inference import vc_t
from ..integrity import StopCheckFailed, sha256_file
from ..readerfloor import partitions_ref, run_partitions, splits_ref
from ..readers import read_lists, resampled_labels
from ..transfer import classify_family, gap_rule, transfer_gap
from . import paper3_phase0_data as P

APPROVED_PROTOCOL = "5467878de66df4ecb54bf44e122b7519afdc8bbd5c77e617b0e0b515a395b2be"
PARTITION_SHA = "b9e575c21d9d7def3bbfac7508352bcb572161cf386a32a066ee53976d46f765"
ARCHS = P.ARCHS
B_T, SEED_T = 5000, 20261111
B_FLOOR, SEED_FLOOR_BOOT, SEED_PART, N_PART = 2000, 20261111, 20261122, 100
DELTA, DELTA_D = 0.03, 0.05
TOL = 1e-9                                      # Deviation 3
QKEY = {"WRAW": "within", "DCE": "dce"}
RECORDED_REFS = {  # earlier locked results used by reproduction checks 1-3
    "results_v5.json": "2ac6f04b53d5e41638713ee2a9aaec9f6332f021d1739e6b4d766802d88e0f2c",
    "results_v6.json": "1056fe8113bac91143f1b8ddc5ba2c0c04ebba0280cc9161cf1ba7dc55f0ffd8",
    "results_v7.json": "0cec8c80c0cd45725455896cb62c2984d1be85974026203d2f182946f5593461",
}


def _qty(M, name, arch, arm, concepts):
    idx = [P.COL[(s, arch, arm)] for s in P.SEEDS]
    return set_mean(M[QKEY[name]][..., idx, :], [P.CI[c] for c in concepts])


def contrast_values(full, boot, ref, name, terms, concepts=P.K):
    """Per-seed full-data values (S,) and bootstrap seed means (B,) of sum_t c_t * Q(arch_t, arm_t).
    A replicate is NaN if any seed is NaN in it."""
    f = sum(c * _qty(full[ref], name, A, a, concepts) for c, A, a in terms)
    bt = sum(c * _qty(boot[ref], name, A, a, concepts) for c, A, a in terms)
    with np.errstate(all="ignore"):
        mb = np.nanmean(bt, axis=1)
        mb[np.isnan(bt).any(axis=1)] = np.nan
    return np.asarray(f, float), np.asarray(mb, float)


def D(A, a="C0f", b="P1f"):
    return [(+1, A, a), (-1, A, b)]


def floor_contrast(O, A, a, b, concepts=P.K):
    """Reader-floor values (model columns only, MODEL_COLS order): per-seed full (S,), bootstrap seed means (B,)."""
    js = [P.K.index(c) for c in concepts]
    ia = [P.MCOL[(A, a, s)] for s in P.SEEDS]
    ib = [P.MCOL[(A, b, s)] for s in P.SEEDS]
    Dv = O[:, ia][:, :, js].mean(2) - O[:, ib][:, :, js].mean(2)
    return Dv[0], Dv[1:].mean(1)


def _as_phase0(st):
    """The Phase 0 results file names the image variances by reference."""
    st["v_img_ref"] = st.pop("v_img_ind")
    st["v_img_D7CAL"] = st.pop("v_img_src")
    keys = ["m", "se", "nu", "lo", "hi", "p0", "p_eq", "p_size", "v_img_ref", "v_img_D7CAL", "v_seed", "seed_share",
            "per_seed", "sd_seed", "n_same_sign", "check_v_img_joint", "check_se_joint", "delta"]
    return {k: st[k] for k in keys}


def run(LOG, REFD, ref_v5, ref_v6, ref_v7, n_boot=B_T, n_boot8=B_FLOOR, n_part=N_PART, check=True, log=print):
    out = dict(protocol_sha256=APPROVED_PROTOCOL, settings=dict(B_T=n_boot, seed_T=SEED_T, B_v8=n_boot8,
                                                                 n_partitions=n_part, delta=DELTA, delta_D=DELTA_D))
    t0 = time.time()
    E = REFD["EASY"]
    refs = [(r, P.score_matrix(LOG, r), REFD[r]["L"], REFD[r]["d"]) for r in P.REFS]
    relabel = {"EASY": resampled_labels(read_lists(E["reads"], E["read_img"], len(E["d"])))}
    full, boot = bootstrap_references(refs, ("within", "dce"), n_boot, SEED_T, dce_idx=P.KJ, relabel=relabel,
                                      log_every=500, log=log)
    W = lambda ref, A: contrast_values(full, boot, ref, "WRAW", D(A))
    DCE = lambda A, a, b: contrast_values(full, boot, "EASY", "DCE", D(A, a, b))
    chk = {}
    for A in ARCHS:
        for ref, key in (("EASY", f"S2_W_EASY_{A}"), ("D7CAL", f"S2_W_D7CAL_{A}")):
            st = vc_t(*W(ref, A), DELTA)
            chk[f"W_{ref}_{A}_vs_v6"] = max(abs(st["m"] - ref_v6[key]["m"]), abs(st["se"] - ref_v6[key]["se"]))
        st = vc_t(*DCE(A, "SOFT", "P1f"), DELTA_D)
        chk[f"Dsoft_{A}_vs_v7"] = max(abs(st["m"] - ref_v7[f"Dsoft_{A}"]["m"]), abs(st["se"] - ref_v7[f"Dsoft_{A}"]["se"]))
    out["checks_1_2"] = chk
    worst = max(chk.values())
    log(f"Checks 1-2 (W_E vs v6; Dsoft vs v7): largest difference {worst:.2e}")
    if check and worst > TOL:
        raise RuntimeError("Reproduction check 1 or 2 failed; the protocol stops here.")
    T = {}
    for A in ARCHS:
        fE, mE = W("EASY", A)
        fD, mD = W("D7CAL", A)
        st = _as_phase0(transfer_gap(fE, mE, fD, mD, DELTA))
        st["delta_EASY"] = float(fE.mean())
        st["delta_D7CAL"] = float(fD.mean())
        T[f"T_{A}"] = st
    out["primary_P0T"] = classify_family(T, primary=True)
    out["rule3"] = gap_rule(T, [f"T_{A}" for A in ARCHS], 3)
    st0 = vc_t(*W("PH2", "A0"), DELTA)
    d3 = max(abs(st0["m"] - ref_v5["S5_W_PH2"]["m"]), abs(st0["se"] - ref_v5["S5_W_PH2"]["se"]))
    out["check_3_PH2_A0_vs_v5"] = d3
    log(f"Check 3 (A0 PH2 W_E vs v5 S5_W_PH2): difference {d3:.2e}")
    if check and d3 > TOL:
        raise RuntimeError("Reproduction check 3 failed; no PH2 number is reported.")
    S1w, S1t = {}, {}
    for A in ARCHS:
        S1w[f"W_PH2_{A}"] = vc_t(*W("PH2", A), DELTA)
        fP, mP = W("PH2", A)
        fD, mD = W("D7CAL", A)
        S1t[f"T_PH2_{A}"] = _as_phase0(transfer_gap(fP, mP, fD, mD, DELTA))
    out["secondary1_W_PH2"] = classify_family(S1w, primary=False)
    out["secondary1_T_PH2"] = classify_family(S1t, primary=False)
    out["secondary2_DCE_C0f_minus_SOFT"] = classify_family(
        {f"DCE_C0f-SOFT_{A}": vc_t(*DCE(A, "C0f", "SOFT"), DELTA_D) for A in ARCHS}, primary=False)
    D8 = P.floor_data(LOG, REFD)
    Pm, combos = partitions_ref(D8["counts"], n_part, SEED_PART, 3)
    ph = hashlib.sha256(np.ascontiguousarray(Pm, np.int64).tobytes()).hexdigest()
    out["check_4_partition_sha256"] = ph
    log(f"Check 4 (partition hash): {ph}")
    if check and ph != PARTITION_SHA:
        raise RuntimeError("Partition hash differs from v8; the protocol stops here.")
    parts = splits_ref(D8, Pm, combos)
    Wb = np.vstack([np.ones((1, len(D8["d"]))), stratified_weights(D8["d"], n_boot8, SEED_FLOOR_BOOT)])
    O, _ = run_partitions(D8, parts, Wb, ("dce",), label="S3 matched DCE", log=log)
    S3 = {}
    for A in ARCHS:
        st = vc_t(*floor_contrast(O["dce"][:, 1:], A, "C0f", "P1f"), DELTA_D)
        st["class"], st["detail"] = "DESCRIPTIVE", "no class used in any decision"
        S3[f"mDCE_C0f-P1f_{A}"] = st
    out["secondary3_matched_DCE_C0f_minus_P1f"] = S3
    out["rules_1_2_from_existing_results"] = dict(rule1="HARM NOT SUPPORTED (not shown) - v8 sensitivity.S6.E_C0f_<arch>",
                                                  rule2="NOT SHOWN - v8 secondary.E_P1f_<arch>")
    out["minutes"] = round((time.time() - t0) / 60, 1)
    return out


def score(protocol, in_dir, v5_json, v6_json, v7_json, log=print, **kw):
    """Checks the protocol hash, loads and checks the inputs, and runs the locked Phase 0 analysis."""
    if sha256_file(protocol) != APPROVED_PROTOCOL:
        raise StopCheckFailed("Protocol file differs from the approved DRAFT 3.")
    for p, (name, want) in zip((v5_json, v6_json, v7_json), sorted(RECORDED_REFS.items())):
        if sha256_file(p) != want:
            raise StopCheckFailed(f"{name} ({p}) differs from the recorded SHA-256.")
    LOG, REFD, _ = P.load_inputs(in_dir)
    log(f"Stop-checks passed: protocol, {len(RECORDED_REFS)} earlier results files, {len(P.RECORDED_INPUTS)} input files")
    refs = []
    for p in (v5_json, v6_json, v7_json):
        with open(p) as fh:
            refs.append(json.load(fh)["contrasts"])
    return run(LOG, REFD, *refs, log=log, **kw)
