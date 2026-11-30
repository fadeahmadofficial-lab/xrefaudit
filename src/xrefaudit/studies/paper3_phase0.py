"""Paper 3, v9 Phase 0 as an XRefAudit study (protocol DRAFT 3, SHA-256 5467878d...; Deviation 3: TOL 1e-9).

Primary P0-T: T = Delta_EASY - Delta_D7CAL, Delta = W_E(C0f) - W_E(P1f) averaged over K, for architectures A0-A3;
EASY is the blinded multi-reader consensus (independent), D7CAL the training atlas's own labels (in-source).
Holm over the 4; rule 3: TRANSFER GAP SHOWN when at least 3 of 4 are EFFECT < 0.

What runs where. The package computes the transfer gap, every VC-t interval, Holm, the classification and rule 3.
The data loading, the multi-reference bootstrap with EASY reader resampling (v6/v7 drivers) and the reader-floor
partitions for Secondary 3 (v8) still run from Paper 3's legacy scoring files, passed in as legacy_dir; porting them
is a separate step. score() reproduces v9/results_phase0.json (123f15a5...) to within 1e-9; see
tests/test_regression_phase0_study.py.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

from ..inference import vc_t
from ..transfer import classify_family, gap_rule, transfer_gap

APPROVED_PROTOCOL = "5467878de66df4ecb54bf44e122b7519afdc8bbd5c77e617b0e0b515a395b2be"
PARTITION_SHA = "b9e575c21d9d7def3bbfac7508352bcb572161cf386a32a066ee53976d46f765"
ARCHS = ["A0", "A1", "A2", "A3"]
B_T, SEED_T = 5000, 20261111
DELTA, DELTA_D = 0.03, 0.05
TOL = 1e-9                                      # Deviation 3
LEGACY_FILES = ("v7_score_driver.py", "v6_score_driver.py", "v5_lib_score.py", "v5_score_driver.py",
                "v5a_lib_extra.py", "v8_floor.py")


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _legacy(legacy_dir):
    if legacy_dir not in sys.path:
        sys.path.insert(0, legacy_dir)
    import v7_score_driver as V7
    import v8_floor as V8
    return V7, V8


def _as_phase0(st):
    """The Phase 0 results file names the image variances by reference."""
    st["v_img_ref"] = st.pop("v_img_ind")
    st["v_img_D7CAL"] = st.pop("v_img_src")
    keys = ["m", "se", "nu", "lo", "hi", "p0", "p_eq", "p_size", "v_img_ref", "v_img_D7CAL", "v_seed", "seed_share",
            "per_seed", "sd_seed", "n_same_sign", "check_v_img_joint", "check_se_joint", "delta"]
    return {k: st[k] for k in keys}


def run(V7, V8, LOG, REFD, D8, ref_v5, ref_v6, ref_v7, n_boot=B_T, n_boot8=2000, n_part=100, check=True, log=print):
    out = dict(protocol_sha256=APPROVED_PROTOCOL, settings=dict(B_T=n_boot, seed_T=SEED_T, B_v8=n_boot8,
                                                                 n_partitions=n_part, delta=DELTA, delta_D=DELTA_D))
    t0 = time.time()
    full, boot, SM = V7.run_bootstrap(LOG, REFD, n_boot, SEED_T)
    W = lambda ref, A: V7.contrast_values(full, boot, V7.C(ref, "WRAW", V7.D(A)))
    DCE = lambda A, a, b: V7.contrast_values(full, boot, V7.C("EASY", "DCE", V7.D(A, a, b)))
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
    P = {}
    for A in ARCHS:
        fE, mE = W("EASY", A)
        fD, mD = W("D7CAL", A)
        st = _as_phase0(transfer_gap(fE, mE, fD, mD, DELTA))
        st["delta_EASY"] = float(fE.mean())
        st["delta_D7CAL"] = float(fD.mean())
        P[f"T_{A}"] = st
    out["primary_P0T"] = classify_family(P, primary=True)
    out["rule3"] = gap_rule(P, [f"T_{A}" for A in ARCHS], 3)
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
    Pm, combos = V8.partitions_ref(D8["counts"], n_part, V8.SEED_PART, 3)
    ph = hashlib.sha256(np.ascontiguousarray(Pm, np.int64).tobytes()).hexdigest()
    out["check_4_partition_sha256"] = ph
    log(f"Check 4 (partition hash): {ph}")
    if check and ph != PARTITION_SHA:
        raise RuntimeError("Partition hash differs from v8; the protocol stops here.")
    parts = V8.splits_ref3(D8, Pm, combos)
    Wb = np.vstack([np.ones((1, len(D8["d"]))), V8.boot_weights(D8["d"], n_boot8, V8.SEED_BOOT)])
    O, _ = V8.run_partitions(D8, parts, Wb, ("dce",), label="S3 matched DCE")
    Od = dict(model=O["dce"][:, 1:])
    S3 = {}
    for A in ARCHS:
        st = vc_t(*V8.contrast_values(Od, "model", A, "C0f", "P1f"), DELTA_D)
        st["class"], st["detail"] = "DESCRIPTIVE", "no class used in any decision"
        S3[f"mDCE_C0f-P1f_{A}"] = st
    out["secondary3_matched_DCE_C0f_minus_P1f"] = S3
    out["rules_1_2_from_existing_results"] = dict(rule1="HARM NOT SUPPORTED (not shown) - v8 sensitivity.S6.E_C0f_<arch>",
                                                  rule2="NOT SHOWN - v8 secondary.E_P1f_<arch>")
    out["minutes"] = round((time.time() - t0) / 60, 1)
    return out


def score(legacy_dir, protocol, in_dir, v5_json, v6_json, v7_json, log=print):
    if _sha(protocol) != APPROVED_PROTOCOL:
        raise RuntimeError("Protocol file differs from the approved DRAFT 3.")
    for f in LEGACY_FILES:
        log(f"legacy {f} SHA-256: {_sha(os.path.join(legacy_dir, f))}")
    V7, V8 = _legacy(legacy_dir)
    LOG, REFD, bridge = V7.load_inputs(in_dir, require_bridge=True)
    if bridge.get("fired"):
        raise RuntimeError("bridge rule fired")
    D8 = V8.load(in_dir)
    refs = [json.load(open(p))["contrasts"] for p in (v5_json, v6_json, v7_json)]
    return run(V7, V8, LOG, REFD, D8, *refs, log=log)
