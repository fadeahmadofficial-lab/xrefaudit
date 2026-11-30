"""Synthetic tests of the whole pipeline (estimands -> bootstrap -> contrasts -> VC-t -> Holm -> classification ->
replication rule) on fully simulated data. No real data is used, so these ship with the package.

Design: 170 positives, 580 negatives (the Phase 2 primary pool sizes), 2 concepts; arms R0, R50, R100, R150 at
lambda 0, 0.5, 1, 1.5; architectures A0, A3 with the Phase 2 noise calibration; 8 seeds; B = 200 bootstrap
replicates. Pass criteria, fixed before the first run:
  planted gamma = +0.20: P(EFFECT > 0) >= 0.80 in each architecture and no EFFECT < 0 (and the mirror for -0.20);
  null gamma = 0: per architecture, the number of data sets with EFFECT (either sign) <= the binomial 97.5% upper
  bound for that many data sets at 0.05.
Runtime: about 2-4 minutes. Set XREFAUDIT_FAST=1 to skip."""
import math
import os

import numpy as np
import pytest

from xrefaudit.bootstrap import bootstrap
from xrefaudit.contrasts import contrast, evaluate, slope_terms, slope_weights
from xrefaudit.decision import replication_rule
from xrefaudit.simulate import PHASE2_NOISE, dose_bias, simulate_logits, synthetic_design

LEV = {"R0": 0.0, "R50": 0.5, "R100": 1.0, "R150": 1.5}
W = slope_weights(LEV)
ARCHS, SEEDS = ("A0", "A3"), tuple(range(11, 19))
CONC = ["c1", "c2"]
CIDX = {c: j for j, c in enumerate(CONC)}
SPECS = {f"T_{A}": contrast("O", slope_terms(A, W), CONC, fam="T", prediction="> 0") for A in ARCHS}
N_BOOT = 200
slow = pytest.mark.skipif(os.environ.get("XREFAUDIT_FAST") == "1", reason="XREFAUDIT_FAST=1")


def one(rs, d, L, gamma):
    LOG = simulate_logits(rs, d, L, dose_bias(LEV, gamma), SEEDS)
    cols = [(s, A, a) for A in ARCHS for a in LEV for s in SEEDS]
    col = {c: i for i, c in enumerate(cols)}
    S = np.stack([LOG[c] for c in cols], 1)
    full, boot = bootstrap(S, L, d, {"offset"}, N_BOOT, seed=int(rs.randint(2 ** 31)))
    res = evaluate(full, boot, col, SPECS, {"T": list(SPECS)}, SEEDS, CIDX)
    return res, replication_rule(res, ARCHS, key="T_{A}")[0]


def run(gamma, nsim, seed):
    rs = np.random.RandomState(seed)
    d, L = synthetic_design(rs, 170, 580, len(CONC), prevalence=0.35)
    cnt = {A: {"pos": 0, "neg": 0} for A in ARCHS}
    outcomes = {}
    for _ in range(nsim):
        res, o = one(rs, d, L, gamma)
        outcomes[o] = outcomes.get(o, 0) + 1
        for A in ARCHS:
            st = res[f"T_{A}"]
            cnt[A]["pos"] += st["class"] == "EFFECT" and st["m"] > 0
            cnt[A]["neg"] += st["class"] == "EFFECT" and st["m"] < 0
    return cnt, outcomes


def binom_upper(n, p, q=0.975):
    c = 0.0
    for k in range(n + 1):
        c += math.comb(n, k) * p ** k * (1 - p) ** (n - k)
        if c >= q:
            return k
    return n


@slow
@pytest.mark.parametrize("gamma,want,other", [(0.20, "pos", "neg"), (-0.20, "neg", "pos")])
def test_planted_dose_response_is_found(gamma, want, other):
    nsim = 20
    cnt, outcomes = run(gamma, nsim, 1000 + (0 if gamma > 0 else 1))
    print(f"gamma {gamma:+.2f}: {cnt} | outcomes {outcomes}")
    for A in ARCHS:
        assert cnt[A][want] / nsim >= 0.80 and cnt[A][other] == 0


@slow
def test_null_false_positive_rate():
    nsim = 60
    cnt, outcomes = run(0.0, nsim, 3000)
    ub = binom_upper(nsim, 0.05)
    print(f"null: {cnt} (bound {ub} of {nsim}) | outcomes {outcomes}")
    for A in ARCHS:
        assert cnt[A]["pos"] + cnt[A]["neg"] <= ub
