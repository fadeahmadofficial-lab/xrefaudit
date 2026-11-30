"""Validity of the decision machinery itself, on simulated data with known truth.

Two levels, stated per test:
  INFERENCE level (fast): per-seed values and bootstrap replicates are drawn from a known model with image and
  seed variance, with the bootstrap assumed correct. These tests check the VC-t formula, Satterthwaite df, TOST,
  Holm, the classification order and the flags. They cannot show that the AUROC bootstrap itself estimates the
  image variance correctly; that is covered by the pipeline tests below and in test_synthetic.py.
  PIPELINE level (slow, skipped with XREFAUDIT_FAST=1): simulated logits -> W -> multi-reference bootstrap ->
  transfer gap -> Holm -> classification, with a known zero or nonzero gap.
Pass criteria were fixed before the first run. Monte Carlo (MC) bounds: 3 MC standard errors, or the binomial
97.5% upper bound for counts of rare events."""
import math
import os

import numpy as np
import pytest

from xrefaudit.bootstrap import bootstrap_references
from xrefaudit.estimands import set_mean
from xrefaudit.inference import classify, finalize, holm, vc_t
from xrefaudit.integrity import StopCheckFailed, check_files, check_training_record, sha256_file
from xrefaudit.simulate import synthetic_design
from xrefaudit.transfer import classify_family, gap_rule, transfer_gap

slow = pytest.mark.skipif(os.environ.get("XREFAUDIT_FAST") == "1", reason="XREFAUDIT_FAST=1")
S_SEEDS, B = 8, 400


def binom_upper(n, p, q=0.975):
    c = 0.0
    for k in range(n + 1):
        c += math.comb(n, k) * p ** k * (1 - p) ** (n - k)
        if c >= q:
            return k
    return n


def draw(rs, theta, sd_img, sd_seed, S=S_SEEDS, nb=B):
    """Per-seed values share one image deviation (same images for all seeds); bootstrap replicates of the seed mean
    vary with the image deviation only. Returns (d_full (S,), m_boot (nb,))."""
    img = sd_img * rs.randn()
    d = theta + img + sd_seed * rs.randn(S)
    return d, d.mean() + sd_img * rs.randn(nb)


@slow
# ------------------------------------------------------------------ inference level
@pytest.mark.parametrize("sd_img,sd_seed", [(0.03, 0.04), (0.04, 0.0001), (0.001, 0.05)])
def test_vct_interval_coverage(sd_img, sd_seed):
    """Proves: with image and seed variance present (and each alone), the 95% VC-t interval covers the true value
    at the nominal rate. Cannot prove: that a real AUROC bootstrap gives the right image variance."""
    rs = np.random.RandomState(20261201)
    n, theta, hit = 2000, 0.10, 0
    for _ in range(n):
        st = vc_t(*draw(rs, theta, sd_img, sd_seed))
        hit += st["lo"] <= theta <= st["hi"]
    cov, mc = hit / n, math.sqrt(0.95 * 0.05 / n)
    print(f"coverage sd_img={sd_img} sd_seed={sd_seed}: {cov:.4f} (MC SE {mc:.4f})")
    assert abs(cov - 0.95) <= 3 * mc + 0.01        # 0.01 allows for B = 400 replicates estimating v_img


@slow
def test_transfer_gap_coverage_disjoint_references():
    """Proves: for two disjoint references resampled independently, adding the two image variances gives nominal
    coverage of T. Cannot prove: anything for overlapping image sets (see test_overlap_would_need_covariance)."""
    rs = np.random.RandomState(7)
    n, T, hit = 2000, -0.10, 0
    for _ in range(n):
        dI, mI = draw(rs, 0.00, 0.03, 0.03)
        dS, mS = draw(rs, 0.10, 0.03, 0.03)
        st = transfer_gap(dI, mI, dS, mS)
        hit += st["lo"] <= T <= st["hi"]
    cov, mc = hit / n, math.sqrt(0.95 * 0.05 / n)
    print(f"T coverage: {cov:.4f} (MC SE {mc:.4f})")
    assert abs(cov - 0.95) <= 3 * mc + 0.01


@slow
def test_overlap_would_need_covariance():
    """Documents a limit: if the two references shared images and the shared image deviation entered both with
    the same sign, the additive variance would be wrong (here too large, so conservative); with opposite signs it
    would be too small. XRefAudit's transfer_gap assumes disjoint image sets."""
    rs = np.random.RandomState(8)
    n, T, hit = 2000, -0.10, 0
    for _ in range(n):
        img = 0.04 * rs.randn()
        dI = 0.00 + img + 0.01 * rs.randn(8)
        dS = 0.10 + img + 0.01 * rs.randn(8)
        bimg = 0.04 * rs.randn(B)                    # paired bootstrap: the same draw moves both
        st = transfer_gap(dI, dI.mean() + bimg, dS, dS.mean() + bimg)
        hit += st["lo"] <= T <= st["hi"]
    print(f"T coverage with fully shared images: {hit / n:.4f} (over-covers: additive variance ignores covariance)")
    assert hit / n > 0.99


def test_classification_known_cases():
    """Proves: the order NEGLIGIBLE -> EFFECT -> INCONCLUSIVE and the size flag on constructed statistics."""
    assert classify(0.001, 0.9, 0.001, 1.0)[0] == "NEGLIGIBLE"
    assert classify(0.010, 0.01, 0.01, 1.0) == ("NEGLIGIBLE", "nonzero, smaller than delta")
    assert classify(0.20, 1e-6, 0.99, 1e-4) == ("EFFECT", ">0, at least delta")
    assert classify(-0.05, 0.01, 0.6, 0.3) == ("EFFECT", "<0")
    assert classify(0.02, 0.4, 0.4, 0.9)[0] == "INCONCLUSIVE"


@slow
@pytest.mark.parametrize("theta,sd,want,rate", [(0.0, 0.004, "NEGLIGIBLE", 0.95), (0.20, 0.02, "EFFECT", 0.95),
                                                (0.015, 0.04, "INCONCLUSIVE", 0.80)])
def test_classification_rates(theta, sd, want, rate):
    """Proves: known-negligible, known-effect and underpowered settings land in the intended class at a high
    rate. The rates are properties of these settings, not general guarantees."""
    rs = np.random.RandomState(int(theta * 1000) + 3)
    n, got = 1000, 0
    for _ in range(n):
        st = vc_t(*draw(rs, theta, sd, sd))
        got += classify(st["m"], st["p0"], st["p_eq"], st["p_size"])[0] == want
    print(f"theta={theta}, sd={sd}: {want} in {got}/{n}")
    assert got / n >= rate


@slow
def test_tost_at_the_margin_is_level_alpha():
    """Proves: when the true value sits exactly at the margin (theta = delta = 0.03), NEGLIGIBLE is declared in at
    most about 5% of runs, so 'negligible' is not an artefact of low power."""
    rs = np.random.RandomState(11)
    n, neg = 3000, 0
    for _ in range(n):
        st = vc_t(*draw(rs, 0.03, 0.006, 0.006), delta=0.03)
        neg += st["p_eq"] < 0.05
    ub = binom_upper(n, 0.05)
    print(f"NEGLIGIBLE at theta = delta: {neg}/{n} (bound {ub})")
    assert neg <= ub


@slow
def test_holm_controls_familywise_error_under_global_null():
    """Proves: with four independent null contrasts classified as a primary family, the chance of at least one
    EFFECT is at most about 5%. Without Holm it would be about 1 - 0.95^4 = 19%."""
    rs = np.random.RandomState(12)
    n, fw, fw_raw = 2000, 0, 0
    for _ in range(n):
        fam = {f"T_{k}": vc_t(*draw(rs, 0.0, 0.03, 0.03)) for k in range(4)}
        fw_raw += any(st["p0"] < 0.05 for st in fam.values())
        classify_family(fam, primary=True)
        fw += any(st["class"] == "EFFECT" for st in fam.values())
    ub = binom_upper(n, 0.05)
    print(f"familywise EFFECT under the global null: Holm {fw}/{n} (bound {ub}); unadjusted {fw_raw}/{n}")
    assert fw <= ub and fw_raw > 2 * fw


def test_holm_by_hand_is_monotone():
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.20]), [0.04, 0.09, 0.09, 0.20])


@pytest.mark.parametrize("same_sign,flag", [(8, False), (6, False), (5, True), (4, True)])
def test_seed_stability_boundary(same_sign, flag):
    """Proves: an EFFECT is flagged seed-unstable exactly when fewer than 6 of 8 seeds share its sign."""
    st = dict(m=0.1, lo=0.05, hi=0.15, p0_used=0.001, p_eq_used=0.9, p_size=0.5, n_same_sign=same_sign)
    cls, det = finalize(st, primary=True)
    assert cls == "EFFECT" and (("seed-unstable" in det) == flag)


def test_stop_checks_fail_on_one_changed_byte(tmp_path):
    """Proves: changing one byte anywhere in an input, model output or training record file stops the audit, and
    a missing file stops it. Cannot prove: that a study wires every file it reads through check_files (that is
    checked by the regression tests, which hash every input)."""
    names = {"inputs.npz": os.urandom(4096), "model_outputs.npz": os.urandom(4096), "training_record.json": b'{"a":1}'}
    for k, v in names.items():
        (tmp_path / k).write_bytes(v)
    rec = {k: sha256_file(tmp_path / k) for k in names}
    assert check_files(str(tmp_path), rec) == rec
    for k, v in names.items():
        for pos in (0, len(v) // 2, len(v) - 1):
            b = bytearray(v)
            b[pos] ^= 0x01
            (tmp_path / k).write_bytes(bytes(b))
            with pytest.raises(StopCheckFailed):
                check_files(str(tmp_path), rec)
            (tmp_path / k).write_bytes(v)
    (tmp_path / "inputs.npz").unlink()
    with pytest.raises(StopCheckFailed):
        check_files(str(tmp_path), rec)


def test_training_record_check_fails_on_changed_field():
    """Proves: a training record trained under another protocol, with another evaluation pool, flagged as a smoke
    test, or with another arm hash stops the audit."""
    good = dict(protocol_sha256="p", deviations_sha256="d", smoke_test=False,
                eval_pools={"primary": dict(exclusion_sha256="e", pool_sha256="q")}, per_arm={"R0": dict(arm_sha256="a")})
    kw = dict(approved=("p", "d"), recorded_pools={"primary": ("e", "q")}, arm_hashes={"R0": "a"}, arms=["R0"], name="m")
    check_training_record(good, **kw)
    bads = [dict(good, protocol_sha256="x"), dict(good, deviations_sha256="x"), dict(good, smoke_test=True),
            dict(good, eval_pools={"primary": dict(exclusion_sha256="e", pool_sha256="x")}),
            dict(good, per_arm={"R0": dict(arm_sha256="x")})]
    for bad in bads:
        with pytest.raises(StopCheckFailed):
            check_training_record(bad, **kw)


# ------------------------------------------------------------------ pipeline level
def _sim_reference(rs, n_pos, n_neg, gain, seeds):
    """One reference with 2 concepts; per seed a P1f and a C0f score. C0f separates concept-positive from
    concept-negative images by `gain` more (in logit units) than P1f. Image effects are shared across seeds."""
    d, L = synthetic_design(rs, n_pos, n_neg, 2, prevalence=0.35)
    img = rs.randn(*L.shape)
    cols, blocks = [], []
    for arm, g in (("P1f", 0.0), ("C0f", gain)):
        u = 0.4 * rs.randn(*L.shape)
        for s in seeds:
            blocks.append((1.2 + g) * L + 0.7 * img + u + 0.6 * rs.randn(*L.shape))
            cols.append((s, arm))
    return np.stack(blocks, 1), L, d, {c: i for i, c in enumerate(cols)}


def _delta(full, boot, col, seeds):
    q = lambda M, arm: set_mean(M["within"][..., [col[(s, arm)] for s in seeds], :], [0, 1])
    f = q(full, "C0f") - q(full, "P1f")
    bt = q(boot, "C0f") - q(boot, "P1f")
    return np.asarray(f, float), np.asarray(np.nanmean(bt, 1), float)


def _gap_run(gain_src, gain_ind, nsim, seed):
    rs = np.random.RandomState(seed)
    seeds = tuple(range(8))
    out = []
    for _ in range(nsim):
        fam = {}
        for k in range(4):                                   # four "architectures" per data set
            Ss, Ls, ds, col = _sim_reference(rs, 60, 105, gain_src, seeds)     # in-source, 165 images
            Si, Li, di, _ = _sim_reference(rs, 129, 113, gain_ind, seeds)      # independent, 242 images
            full, boot = bootstrap_references([("IND", Si, Li, di), ("SRC", Ss, Ls, ds)], ("within",), 200,
                                              seed=int(rs.randint(2 ** 31)))
            fI, mI = _delta(full["IND"], boot["IND"], col, seeds)
            fS, mS = _delta(full["SRC"], boot["SRC"], col, seeds)
            fam[f"T_{k}"] = transfer_gap(fI, mI, fS, mS)
        classify_family(fam, primary=True)
        out.append((fam, gap_rule(fam, list(fam), 3)["outcome"]))
    return out


@slow
def test_pipeline_planted_transfer_gap_is_found():
    """Proves: a gain planted in-source only (C0f +0.8 logit on the concept in-source, 0 on the independent
    reference) is classified EFFECT < 0 per architecture in >= 80% of runs and the rule 'TRANSFER GAP SHOWN' fires in
    >= 80% of data sets, with no EFFECT > 0."""
    res = _gap_run(0.8, 0.0, 10, 101)
    per = [st for fam, _ in res for st in fam.values()]
    neg = sum(st["class"] == "EFFECT" and st["m"] < 0 for st in per)
    pos = sum(st["class"] == "EFFECT" and st["m"] > 0 for st in per)
    shown = sum(o == "TRANSFER GAP SHOWN" for _, o in res)
    print(f"planted gap: EFFECT<0 in {neg}/{len(per)}, EFFECT>0 {pos}, rule fired {shown}/{len(res)}")
    assert neg / len(per) >= 0.80 and pos == 0 and shown / len(res) >= 0.80


@slow
def test_pipeline_zero_gap_false_positive_rate():
    """Proves: when the same gain holds on both references (true T = 0), EFFECT (either sign) is declared in no more
    contrasts than the binomial bound for Holm-adjusted 5%, and the rule fires rarely. Also reports how often a
    true zero gap is classified NEGLIGIBLE at delta = 0.03 (a power property of these sizes, not a pass criterion)."""
    res = _gap_run(0.8, 0.8, 15, 202)
    per = [st for fam, _ in res for st in fam.values()]
    eff = sum(st["class"] == "EFFECT" for st in per)
    negl = sum(st["class"] == "NEGLIGIBLE" for st in per)
    shown = sum(o == "TRANSFER GAP SHOWN" for _, o in res)
    ub = binom_upper(len(per), 0.05)
    print(f"zero gap: EFFECT {eff}/{len(per)} (bound {ub}); NEGLIGIBLE {negl}/{len(per)}; rule fired {shown}/{len(res)}")
    assert eff <= ub and shown <= 1


def test_phase0_input_stop_check_on_one_changed_byte(tmp_path):
    """Proves: the Phase 0 study's input check (paper3_phase0_data.verify_inputs) stops on a missing file or one
    changed byte in any recorded input, found anywhere below the input folder."""
    from xrefaudit.studies.paper3_phase0_data import _finder, verify_inputs
    sub = tmp_path / "nested"
    sub.mkdir()
    files = {"v5_refs.npz": os.urandom(2048), "markups.json": b'{"x": 1}'}
    for k, v in files.items():
        (sub / k).write_bytes(v)
    rec = {k: sha256_file(sub / k) for k in files}
    assert verify_inputs(_finder(str(tmp_path)), rec) == rec
    b = bytearray(files["v5_refs.npz"])
    b[1000] ^= 0x80
    (sub / "v5_refs.npz").write_bytes(bytes(b))
    with pytest.raises(StopCheckFailed):
        verify_inputs(_finder(str(tmp_path)), rec)
    with pytest.raises(StopCheckFailed):
        verify_inputs(_finder(str(tmp_path)), dict(rec, missing_file="0" * 64))
