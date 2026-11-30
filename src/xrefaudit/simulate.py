"""Simulator for synthetic tests and power planning (Paper 3, Phase 2 protocol section 7.1).

    logit[i, c] = 1.2 * L[i, c] + b_arm * d[i] + 0.7 * img[i, c] + u_arm[i, c] + e[i, c]

img is shared by arms, seeds and architectures (the same images); u_arm is shared by seeds within an arm and
architecture; e is per model. b_arm is the planted diagnosis shift of the concept score for that arm. With
b_arm = gamma * (1 - lambda_arm), a dose-response slope of O against lambda is planted (sign set by gamma); gamma = 0
is the null. The Phase 2 calibration: sd_e / sd_u = 0.6 / 0.4 (A0), 1.1 / 0.7 (A3).
"""
import numpy as np

PHASE2_NOISE = {"A0": {"sd_e": 0.6, "sd_u": 0.4}, "A3": {"sd_e": 1.1, "sd_u": 0.7}}


def synthetic_design(rs, n_pos, n_neg, n_concepts, prevalence=0.4, pos_shift=0.1):
    """Diagnosis d (positives first) and concept labels L (n, C) in {0, 1}; positives have prevalence + pos_shift."""
    d = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    p = np.where(d[:, None] == 1, prevalence + pos_shift, prevalence)
    L = (rs.rand(len(d), n_concepts) < p).astype(float)
    return d, L


def simulate_logits(rs, d, L, arm_bias, seeds, noise=PHASE2_NOISE):
    """arm_bias: {arm: b_arm}; noise: {arch: {'sd_e', 'sd_u'}}. Returns {(seed, arch, arm): (n, C) logits}."""
    n, nc = L.shape
    Lf = np.nan_to_num(L)
    img = rs.randn(n, nc)
    LOG = {}
    for A, par in noise.items():
        for a, b in arm_bias.items():
            u = par["sd_u"] * rs.randn(n, nc)
            for s in seeds:
                LOG[(s, A, a)] = 1.2 * Lf + b * d[:, None] + 0.7 * img + u + par["sd_e"] * rs.randn(n, nc)
    return LOG


def dose_bias(levels, gamma):
    """b_arm = gamma * (1 - lambda) for each dose arm."""
    return {a: gamma * (1 - lam) for a, lam in levels.items()}
