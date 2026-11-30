"""The cross-reference transfer gap T: does a gain measured on the in-source reference hold on an independent one?

For an intervention regime a1 against a baseline a0 and a quantity Q (W in Paper 3):
    Delta_{r,s} = mean over concepts of [Q_r(a1, s) - Q_r(a0, s)]   on reference r, seed s
    T_s = Delta_{ind,s} - Delta_{src,s},   T = mean_s T_s
T < 0: the gain is smaller on the independent reference.

Inference (Paper 3 Phase 0 protocol, section 3): the two references are disjoint image sets, resampled independently,
so the image variance of T is var(m_ind) + var(m_src), where m_r are the bootstrap replicates of the seed mean of
Delta on reference r; se^2 = var(m_ind) + var(m_src) + s_T^2 / S; Satterthwaite df on the seed part; p-values and
interval as VC-t; classification two-sided (NEGLIGIBLE -> EFFECT -> INCONCLUSIVE), Holm over the primary family.
check_v_img_joint / check_se_joint recompute the image variance from paired replicates (sample covariance included);
they are reported as a check and never used in a decision.

Ported from Paper 3's phase0.py (t_stats, classify_family, rule 3); same arithmetic and order of operations.
"""
import math

import numpy as np

from .inference import DELTA, SEED_STABLE_MIN, finalize, holm
from .tdist import t_cdf, t_ppf


def transfer_gap(d_ind, m_ind, d_src, m_src, delta=DELTA):
    """d_ind, d_src: per-seed Delta on the independent and in-source references (S,); m_ind, m_src: bootstrap
    replicates of their seed means (B,), NaN replicates dropped."""
    T_s = np.asarray(d_ind, float) - np.asarray(d_src, float)
    mE, mD = np.asarray(m_ind, float), np.asarray(m_src, float)
    mE, mD = mE[np.isfinite(mE)], mD[np.isfinite(mD)]
    S = len(T_s)
    m = float(T_s.mean())
    vE, vD = float(mE.var(ddof=1)), float(mD.var(ddof=1))
    v_img = vE + vD
    sd = float(T_s.std(ddof=1))
    v_seed = sd ** 2 / S
    se = math.sqrt(v_img + v_seed)
    nu = 1e6 if v_seed == 0 else min(1e6, se ** 4 / (v_seed ** 2 / (S - 1)))
    if se == 0:
        raise ValueError("zero standard error")
    tq = t_ppf(0.975, nu)
    p0 = 2 * (1 - t_cdf(abs(m) / se, nu))
    p_eq = max(1 - t_cdf((m + delta) / se, nu), t_cdf((m - delta) / se, nu))
    p_size = 1 - t_cdf((abs(m) - delta) / se, nu)
    sign = np.sign(m)
    n = min(len(mE), len(mD))
    v_joint = float((mE[:n] - mD[:n]).var(ddof=1))              # check only (includes the sample covariance)
    return dict(m=m, se=se, nu=nu, lo=m - tq * se, hi=m + tq * se, p0=p0, p_eq=p_eq, p_size=p_size,
                v_img_ind=vE, v_img_src=vD, v_seed=v_seed, seed_share=v_seed / (v_img + v_seed),
                per_seed=[float(x) for x in T_s], sd_seed=sd,
                n_same_sign=int((np.sign(T_s) == sign).sum()) if sign != 0 else 0,
                check_v_img_joint=v_joint, check_se_joint=math.sqrt(v_joint + v_seed), delta=delta)


def classify_family(stats, primary, seed_stable_min=SEED_STABLE_MIN):
    """Two-sided classification; Holm over the family for p0 and p_eq when primary. Modifies and returns stats."""
    names = list(stats)
    if primary:
        p0a = holm([stats[n]["p0"] for n in names])
        peqa = holm([stats[n]["p_eq"] for n in names])
    for i, n in enumerate(names):
        st = stats[n]
        st["p0_used"] = float(p0a[i]) if primary else st["p0"]
        st["p_eq_used"] = float(peqa[i]) if primary else st["p_eq"]
        st["holm"] = bool(primary)
        st["class"], st["detail"] = finalize(st, primary, seed_stable_min)
    return stats


def gap_rule(stats, keys, min_negative):
    """TRANSFER GAP SHOWN when at least min_negative of the listed T contrasts are EFFECT < 0 (Paper 3: 3 of 4)."""
    n_neg = sum(1 for k in keys if stats[k]["class"] == "EFFECT" and stats[k]["m"] < 0)
    return dict(n_effect_negative=n_neg, outcome="TRANSFER GAP SHOWN" if n_neg >= min_negative else "difference not shown")
