"""Inference and classification: the VC-t interval, Holm adjustment, and the three-way classification
(NEGLIGIBLE -> EFFECT -> INCONCLUSIVE) with the seed-stability flag.

Ported unchanged from Paper 3's v5_lib_score.py (vc_t, holm, classify, finalize, is_effect). The arithmetic is kept
line for line so that the locked Phase 0 and Phase 2 results reproduce to within 1e-9.

VC-t: for S training seeds, d_full holds the per-seed contrast on the full evaluation set and m_boot the
image-bootstrap replicates of the seed mean. se^2 = v_img + s^2 / S, where v_img is the bootstrap variance of the seed
mean and s the seed standard deviation; degrees of freedom by Satterthwaite (seed part only).
"""
import math

import numpy as np

from .tdist import t_cdf, t_ppf, t_sf

DELTA, ALPHA = 0.03, 0.05
SEED_STABLE_FRACTION = 0.75    # EFFECT is flagged seed-unstable when fewer than this fraction of seeds share its sign
SEED_STABLE_MIN = 6            # = seed_stable_min(8, 0.75), the Paper 3 setting (6 of 8 seeds)


def seed_stable_min(n_seeds, fraction=SEED_STABLE_FRACTION):
    """Smallest number of seeds that must share the effect's sign: ceil(fraction x n_seeds)."""
    return int(math.ceil(fraction * n_seeds - 1e-9))


def vc_t(d_full, m_boot, delta=DELTA):
    """d_full: per-seed contrasts on the full reference (S,); m_boot: image-bootstrap replicates of the seed
    mean (B,), NaN replicates dropped. Returns the statistics dict used throughout XRefAudit."""
    d_full = np.asarray(d_full, float)
    m_boot = np.asarray(m_boot, float)
    m_boot = m_boot[np.isfinite(m_boot)]
    S = len(d_full)
    m = float(d_full.mean())
    v_img = float(m_boot.var(ddof=1))
    sd = float(d_full.std(ddof=1))
    v_seed = sd ** 2 / S
    se = math.sqrt(v_img + v_seed)
    nu = 1e6 if v_seed == 0 else min(1e6, se ** 4 / (v_seed ** 2 / (S - 1)))
    if se == 0:
        raise ValueError("zero standard error")
    tq = t_ppf(0.975, nu)
    p0 = 2 * (1 - t_cdf(abs(m) / se, nu))
    p_eq = max(1 - t_cdf((m + delta) / se, nu), t_cdf((m - delta) / se, nu))
    p_size = 1 - t_cdf((abs(m) - delta) / se, nu)
    p_noninf = 1 - t_cdf((m + delta) / se, nu)          # H0: change <= -delta
    sign = np.sign(m)
    return dict(m=m, se=se, nu=nu, lo=m - tq * se, hi=m + tq * se, p0=p0, p_eq=p_eq, p_size=p_size,
                p_noninf=p_noninf, v_img=v_img, v_seed=v_seed, seed_share=v_seed / (v_img + v_seed),
                per_seed=[float(x) for x in d_full], sd_seed=sd,
                n_same_sign=int((np.sign(d_full) == sign).sum()) if sign != 0 else 0,
                n_boot_used=int(len(m_boot)))


def p0_tail(st):
    """Two-sided p0 from the tail directly (no underflow below 1e-16). Reporting aid only; decisions use st['p0']."""
    return 2 * t_sf(abs(st["m"]) / st["se"], st["nu"])


def holm(p):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def classify(m, p0, p_eq, p_size, alpha=ALPHA):
    """Applied in order: NEGLIGIBLE -> EFFECT -> INCONCLUSIVE (p0, p_eq already Holm-adjusted where a family
    applies). Returns (label, detail)."""
    if p_eq < alpha:
        return "NEGLIGIBLE", ("nonzero, smaller than delta" if p0 < alpha else "")
    if p0 < alpha:
        return "EFFECT", (">0" if m > 0 else "<0") + (", at least delta" if p_size < alpha else "")
    return "INCONCLUSIVE", ""


def finalize(st, primary, seed_stable_min=SEED_STABLE_MIN):
    """Classification with the flags: seed-unstable EFFECT (fewer than seed_stable_min seeds in its direction);
    for primaries, an unadjusted interval excluding 0 without a Holm-adjusted pass is stated."""
    cls, det = classify(st["m"], st["p0_used"], st["p_eq_used"], st["p_size"])
    if cls == "EFFECT" and st["n_same_sign"] < seed_stable_min:
        det += ", seed-unstable"
    if primary and cls == "INCONCLUSIVE" and (st["lo"] > 0 or st["hi"] < 0):
        det = "unadjusted 95% interval excludes 0 but Holm-adjusted p0 does not pass"
    return cls, det


def is_effect(c, sign):
    return c["class"] == "EFFECT" and ((c["m"] > 0) if sign > 0 else (c["m"] < 0))
