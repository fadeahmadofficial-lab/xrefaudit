"""The power planner against simulated truth.

Inference level: per-seed values and bootstrap replicates drawn from a known model (as in test_validity.py); the
planner's predicted power, P(NEGLIGIBLE) and image-scaling must match the simulated rates within 3 Monte Carlo
standard errors + 0.02. Pipeline level (slow): the 1/n projection of the image variance for W-based transfer gaps,
checked by simulating references at n and 2n images. Pass criteria fixed before the first run."""
import math
import os

import numpy as np
import pytest

from xrefaudit.inference import classify, vc_t
from xrefaudit.planner import from_result, mde, plan, project
from xrefaudit.transfer import transfer_gap

slow = pytest.mark.skipif(os.environ.get("XREFAUDIT_FAST") == "1", reason="XREFAUDIT_FAST=1")


def draw(rs, theta, sd_img, sd_seed, S=8, nb=400):
    img = sd_img * rs.randn()
    d = theta + img + sd_seed * rs.randn(S)
    return d, d.mean() + sd_img * rs.randn(nb)


def test_plan_basic_relations():
    p = plan(v_img=0.03 ** 2, sd_seed=0.04, n_seeds=8, effect=0.0)
    se, nu = project(0.03 ** 2, 0.04, 8)
    assert abs(p["se"] - math.sqrt(0.03 ** 2 + 0.04 ** 2 / 8)) < 1e-15 and p["se"] == se
    assert abs(p["mde"] - mde(se, nu)) < 1e-15 and 2.7 < p["mde"] / se < 2.9
    assert p["negligible_attainable"] is False and p["p_negligible"] == 0.0
    k = p["image_scale_for_negligible"]
    assert plan(0.03 ** 2, 0.04, 8, image_scale=k * 1.001)["negligible_attainable"]
    assert not plan(0.03 ** 2, 0.04, 8, image_scale=k * 0.999)["negligible_attainable"]
    assert plan(1e-6, 0.2, 8)["image_scale_for_negligible"] is None        # seed term alone too large
    st = vc_t(*draw(np.random.RandomState(0), 0.1, 0.03, 0.04))
    assert set(from_result(st)) == {"v_img", "sd_seed", "n_seeds"}


@slow
@pytest.mark.parametrize("theta,sd_img,sd_seed,k", [(0.06, 0.03, 0.04, 1.0), (0.04, 0.03, 0.02, 1.0),
                                                    (0.06, 0.03, 0.04, 3.0)])
def test_predicted_power_matches_simulation(theta, sd_img, sd_seed, k):
    rs = np.random.RandomState(int(1000 * theta) + int(10 * k))
    n, hit = 2000, 0
    for _ in range(n):
        st = vc_t(*draw(rs, theta, sd_img / math.sqrt(k), sd_seed))
        hit += classify(st["m"], st["p0"], st["p_eq"], st["p_size"])[0] == "EFFECT" and st["m"] > 0
    pred = plan(sd_img ** 2, sd_seed, 8, effect=theta, image_scale=k)["power"]
    emp, mc = hit / n, math.sqrt(pred * (1 - pred) / n)
    print(f"theta {theta} k {k}: predicted power {pred:.3f}, simulated {emp:.3f} (MC SE {mc:.3f})")
    assert abs(emp - pred) <= 3 * mc + 0.02


@slow
def test_predicted_p_negligible_matches_simulation():
    rs = np.random.RandomState(5)
    n, hit = 2000, 0
    for _ in range(n):
        st = vc_t(*draw(rs, 0.0, 0.006, 0.01))
        hit += st["p_eq"] < 0.05
    pred = plan(0.006 ** 2, 0.01, 8, effect=0.0)["p_negligible"]
    emp, mc = hit / n, math.sqrt(max(pred * (1 - pred), 1e-4) / n)
    print(f"P(NEGLIGIBLE): predicted {pred:.3f}, simulated {emp:.3f} (MC SE {mc:.3f})")
    assert abs(emp - pred) <= 3 * mc + 0.02


@slow
def test_image_variance_scales_with_one_over_n_for_W_gaps():
    """Pipeline check of the planner's key assumption, on AUROC-based W gaps with the real reference sizes and
    twice those sizes: mean image variance at 2n / at n should be about 1/2 (accepted: 0.40 to 0.62)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_validity import _delta, _sim_reference
    from xrefaudit.bootstrap import bootstrap_references
    seeds = tuple(range(8))

    def v_img(scale, nsim, seed):
        rs = np.random.RandomState(seed)
        out = []
        for _ in range(nsim):
            Ss, Ls, ds, col = _sim_reference(rs, 60 * scale, 105 * scale, 0.8, seeds)
            Si, Li, di, _ = _sim_reference(rs, 129 * scale, 113 * scale, 0.0, seeds)
            full, boot = bootstrap_references([("I", Si, Li, di), ("S", Ss, Ls, ds)], ("within",), 200,
                                              seed=int(rs.randint(2 ** 31)))
            st = transfer_gap(*_delta(full["I"], boot["I"], col, seeds), *_delta(full["S"], boot["S"], col, seeds))
            out.append(st["v_img_ind"] + st["v_img_src"])
        return float(np.mean(out))
    v1, v2 = v_img(1, 12, 31), v_img(2, 12, 32)
    print(f"image variance: n {v1:.3e}, 2n {v2:.3e}, ratio {v2 / v1:.3f} (planner assumes 0.5)")
    assert 0.40 <= v2 / v1 <= 0.62
