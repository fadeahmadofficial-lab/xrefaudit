"""Unit tests: numbers checked by hand or against closed forms. Fast (seconds)."""
import json
import math
import os

import numpy as np
import pytest

from xrefaudit import integrity as I
from xrefaudit.contrasts import contrast, diff_terms, evaluate, slope_terms, slope_weights
from xrefaudit.decision import replication_rule
from xrefaudit.estimands import auc_cols, concept_metrics, rank_avg_cols, rates_and_dce, set_mean
from xrefaudit.inference import classify, finalize, holm, seed_stable_min, vc_t
from xrefaudit.tdist import t_cdf, t_ppf, t_sf


# ---------------------------------------------------------------- t distribution
@pytest.mark.parametrize("nu,q", [(1, 12.706204736174698), (5, 2.5705818356363146), (10, 2.2281388519649385),
                                  (30, 2.0422724563012373), (1e6, 1.959963984540054)])
def test_t_ppf_known_quantiles(nu, q):
    assert abs(t_ppf(0.975, nu) - q) < 1e-9


def test_t_cdf_symmetry_and_sf():
    for nu in (2, 7.5, 40, 2000):
        for x in (0.3, 1.7, 4.0):
            assert abs(t_cdf(x, nu) + t_cdf(-x, nu) - 1) < 1e-12
            assert abs(t_sf(x, nu) - (1 - t_cdf(x, nu))) < 1e-12
    assert t_sf(40.0, 2000) > 0                          # tail kept where 1 - cdf underflows to 0
    assert 1 - t_cdf(40.0, 2000) == 0.0


# ---------------------------------------------------------------- Holm, classification
@pytest.mark.parametrize("p,want", [([0.03, 0.04], [0.06, 0.06]), ([0.01, 0.20], [0.02, 0.20]),
                                    ([0.20, 0.01], [0.20, 0.02]), ([0.6, 0.7], [1.0, 1.0]),
                                    ([0.02, 0.02], [0.04, 0.04]), ([0.01, 0.04, 0.03], [0.03, 0.06, 0.06])])
def test_holm_by_hand(p, want):
    assert np.allclose(holm(p), want, atol=1e-15)


def test_classify_order():
    assert classify(0.01, 0.001, 0.01, 0.9) == ("NEGLIGIBLE", "nonzero, smaller than delta")
    assert classify(0.0, 0.6, 0.01, 0.9) == ("NEGLIGIBLE", "")
    assert classify(0.10, 0.001, 0.9, 0.001) == ("EFFECT", ">0, at least delta")
    assert classify(-0.05, 0.001, 0.9, 0.3) == ("EFFECT", "<0")
    assert classify(0.05, 0.2, 0.3, 0.5) == ("INCONCLUSIVE", "")


def test_seed_stability_fraction():
    assert seed_stable_min(8, 0.75) == 6 and seed_stable_min(5, 0.75) == 4 and seed_stable_min(10, 0.75) == 8
    st = dict(m=0.1, p0_used=0.001, p_eq_used=0.9, p_size=0.001, lo=0.05, hi=0.15, n_same_sign=5)
    assert finalize(st, True, 6) == ("EFFECT", ">0, at least delta, seed-unstable")
    assert finalize(st, True, 5) == ("EFFECT", ">0, at least delta")


def test_vc_t_formula():
    rs = np.random.RandomState(0)
    d_full = rs.normal(0.05, 0.01, 8)
    m_boot = rs.normal(0.05, 0.02, 400)
    st = vc_t(d_full, m_boot)
    v_img, v_seed = m_boot.var(ddof=1), d_full.var(ddof=1) / 8
    assert abs(st["se"] - math.sqrt(v_img + v_seed)) < 1e-15
    assert abs(st["nu"] - (v_img + v_seed) ** 2 / (v_seed ** 2 / 7)) < 1e-6 * st["nu"]
    assert abs(st["hi"] - st["m"] - t_ppf(0.975, st["nu"]) * st["se"]) < 1e-12


# ---------------------------------------------------------------- slope weights, contrasts
def test_slope_weights_least_squares():
    lev = {"R0": 0.0, "R50": 0.5, "R100": 1.0, "R150": 1.5}
    w = slope_weights(lev)
    assert w == {"R0": -0.75 / 1.25, "R50": -0.25 / 1.25, "R100": 0.25 / 1.25, "R150": 0.75 / 1.25}
    x = np.array(list(lev.values()))
    for y in (np.array([0.1, 0.3, 0.2, 0.7]), np.array([-1.0, 0.0, 2.0, 2.5])):
        assert abs(sum(wk * yk for wk, yk in zip(w.values(), y)) - np.polyfit(x, y, 1)[0]) < 1e-12


# ---------------------------------------------------------------- estimands
def test_auc_by_hand_with_ties():
    pos = np.array([[3.0], [2.0], [2.0]])
    neg = np.array([[2.0], [1.0]])
    # pairs: (3>2, 3>1, 2=2 -> 0.5, 2>1, 2=2 -> 0.5, 2>1) = 5 / 6
    assert abs(auc_cols(pos, neg)[0] - 5 / 6) < 1e-15
    assert np.all(rank_avg_cols(np.array([[1.0], [2.0], [2.0], [5.0]]))[:, 0] == [1, 2.5, 2.5, 4])


def test_offset_zero_when_score_ignores_diagnosis():
    rs = np.random.RandomState(1)
    n = 400
    d = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    L = (rs.rand(n, 1) < 0.5).astype(float)
    # identical score distributions in both classes within each concept stratum: build the positives as a copy
    base = 2 * L[: n // 2] + rs.randn(n // 2, 1)
    S = np.vstack([base, base])[:, None, :]
    Lc = np.vstack([L[: n // 2], L[: n // 2]])
    m = concept_metrics(S, Lc, d)
    assert abs(m["offset"][0, 0]) < 1e-12
    shifted = S.copy()
    shifted[d == 1] += 0.5                                   # positives scored higher at the same concept status
    assert concept_metrics(shifted, Lc, d)["offset"][0, 0] < -0.05


def _rank_case(rs, n=300, nc=3, ties=False):
    d = (rs.rand(n) < 0.3).astype(int)
    L = (rs.rand(n, nc) < 0.4).astype(float)
    L[rs.rand(n, nc) < 0.1] = np.nan                         # missing labels
    S = (L * 1.0 + 0.4 * d[:, None] + rs.randn(n, nc))[:, None, :]
    if ties:
        S = np.round(S, 1)
    return S, L, d


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("g", [np.exp, lambda x: x ** 3 + 2 * x, lambda x: 1 / (1 + np.exp(-x))])
def test_rank_invariance_W_O_DCE(ties, g):
    """W, O and DCE depend on the scores only through their order: unchanged under strictly increasing maps."""
    rs = np.random.RandomState(7)
    S, L, d = _rank_case(rs, ties=ties)
    T = g(S)
    a, b = concept_metrics(S, L, d), concept_metrics(T, L, d)
    for k in ("within", "offset"):
        assert np.array_equal(np.isnan(a[k]), np.isnan(b[k])) and np.allclose(a[k], b[k], atol=1e-12, equal_nan=True)
    da, db = rates_and_dce(S, L, d, [0, 1, 2])[0]["dce"], rates_and_dce(T, L, d, [0, 1, 2])[0]["dce"]
    assert np.allclose(da, db, atol=1e-12, equal_nan=True)


def test_undefined_strata_give_nan():
    S = np.array([[[0.1]], [[0.2]], [[0.3]]])
    L = np.array([[1.0], [1.0], [1.0]])                       # no concept-negative images
    d = np.array([0, 0, 1])
    m = concept_metrics(S, L, d)
    assert np.isnan(m["within"][0, 0]) and np.isnan(m["offset"][0, 0])
    assert np.isnan(set_mean(np.array([[np.nan, np.nan]]), [0, 1])).all()


# ---------------------------------------------------------------- decision rule (Phase 2 section 5)
def _st(m, cls, det="", p0=0.001):
    return {"m": m, "class": cls, "detail": det, "p0_used": p0}


E, N, INC = "EFFECT", "NEGLIGIBLE", "INCONCLUSIVE"
SMALL = "nonzero, smaller than delta"


@pytest.mark.parametrize("a,b,want", [
    (_st(.05, E, ">0"), _st(.04, E, ">0"), "CONFIRMED"),
    (_st(.05, E, ">0"), _st(.015, N, SMALL, .01), "CONFIRMED-SMALL"),
    (_st(.015, N, SMALL, .01), _st(.015, N, SMALL, .02), "CONFIRMED-SMALL"),
    (_st(.05, E, ">0"), _st(.01, INC, "", .3), "PARTIAL"),
    (_st(.01, INC, "", .3), _st(.05, E, ">0"), "PARTIAL"),
    (_st(.05, E, ">0"), _st(-.05, E, "<0"), "NOT CONFIRMED"),
    (_st(.015, N, SMALL, .01), _st(.01, N, "", .4), "NOT CONFIRMED"),
    (_st(-.05, E, "<0"), _st(-.04, E, "<0"), "NOT CONFIRMED"),
    (_st(.01, INC, "", .3), _st(.0, N, "", .9), "NOT CONFIRMED")])
def test_replication_rule(a, b, want):
    assert replication_rule({"P2T_A0": a, "P2T_A3": b}, ("A0", "A3"))[0] == want


# ---------------------------------------------------------------- integrity
def test_stop_check_on_changed_file(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes(b"abc")
    h = I.sha256_file(p)
    assert I.check_files(tmp_path, {"x.txt": h}) == {"x.txt": h}
    p.write_bytes(b"abd")
    with pytest.raises(I.StopCheckFailed):
        I.check_files(tmp_path, {"x.txt": h})
    with pytest.raises(I.StopCheckFailed):
        I.check_files(tmp_path, {"missing.txt": h})


def test_compare_results_detects_differences():
    ref = {"a": {"m": 0.1, "cls": "EFFECT", "per_seed": [1.0, 2.0]}, "n": 3}
    assert I.compare_results(json.loads(json.dumps(ref)), ref)[1] == []
    assert I.compare_results({"a": {"m": 0.1 + 2e-9, "cls": "EFFECT", "per_seed": [1.0, 2.0]}, "n": 3}, ref)[1]
    assert I.compare_results({"a": {"m": 0.1, "cls": "NEGLIGIBLE", "per_seed": [1.0, 2.0]}, "n": 3}, ref)[1]
    assert I.compare_results({"a": {"m": 0.1, "cls": "EFFECT", "per_seed": [1.0]}, "n": 3}, ref)[1]
    assert I.compare_results({"a": {"m": 0.1, "cls": "EFFECT", "per_seed": [1.0, 2.0]}}, ref)[1]


def test_training_record_checks():
    info = {"protocol_sha256": "p", "deviations_sha256": "v", "smoke_test": False,
            "eval_pools": {"primary": {"exclusion_sha256": "e", "pool_sha256": "q"}},
            "per_arm": {"R0": {"arm_sha256": "h"}}}
    I.check_training_record(info, ("p", "v"), {"primary": ("e", "q")}, {"R0": "h"}, ["R0"])
    for field, bad in (("protocol_sha256", "x"), ("smoke_test", True)):
        with pytest.raises(I.StopCheckFailed):
            I.check_training_record({**info, field: bad}, ("p", "v"), {"primary": ("e", "q")}, {"R0": "h"}, ["R0"])
    with pytest.raises(I.StopCheckFailed):
        I.check_training_record(info, ("p", "v"), {"primary": ("e", "q")}, {"R0": "other"}, ["R0"])


# ---------------------------------------------------------------- transfer gap
def test_transfer_gap_by_hand():
    from xrefaudit.transfer import transfer_gap
    rs = np.random.RandomState(3)
    d_ind, d_src = rs.normal(0.01, 0.01, 8), rs.normal(0.06, 0.01, 8)
    m_ind, m_src = rs.normal(0.01, 0.02, 500), rs.normal(0.06, 0.015, 500)
    st = transfer_gap(d_ind, m_ind, d_src, m_src)
    T = d_ind - d_src
    assert abs(st["m"] - T.mean()) < 1e-15 and st["per_seed"] == [float(x) for x in T]
    se = math.sqrt(m_ind.var(ddof=1) + m_src.var(ddof=1) + T.var(ddof=1) / 8)
    assert abs(st["se"] - se) < 1e-15                        # independent references: image variances add
    assert st["m"] < 0 and st["hi"] < 0                      # gain smaller on the independent reference


def test_gap_rule_and_family():
    from xrefaudit.transfer import classify_family, gap_rule
    mk = lambda m, p0, n=8: dict(m=m, p0=p0, p_eq=0.9, p_size=0.001, lo=m - 0.01, hi=m + 0.01, n_same_sign=n)
    fam = classify_family({"T_A0": mk(-0.06, 0.001), "T_A1": mk(-0.05, 0.004), "T_A2": mk(-0.04, 0.02),
                           "T_A3": mk(-0.05, 0.03)}, primary=True)
    assert [round(fam[k]["p0_used"], 6) for k in fam] == [0.004, 0.012, 0.04, 0.04]       # Holm over 4
    assert gap_rule(fam, list(fam), 3)["outcome"] == "TRANSFER GAP SHOWN"
    fam2 = classify_family({"T_A0": mk(-0.06, 0.001), "T_A1": mk(-0.05, 0.3), "T_A2": mk(-0.04, 0.4),
                            "T_A3": mk(0.05, 0.001)}, primary=True)
    assert gap_rule(fam2, list(fam2), 3) == dict(n_effect_negative=1, outcome="difference not shown")
