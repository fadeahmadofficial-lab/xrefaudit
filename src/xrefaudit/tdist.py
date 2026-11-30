"""Student t distribution in pure Python (no scipy), so the same code runs anywhere numpy runs.

Ported unchanged from Paper 3's v5_lib_score.py (SHA-256 2953b4e5...). The regression tests check that every
number in the Phase 0 and Phase 2 results is reproduced to within 1e-9.
"""
import math

import numpy as np


def _betacf(a, b, x, itmax=10000, eps=3e-16):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, dd = 1.0, 1.0 - qab * x / qap
    dd = 1.0 / (dd if abs(dd) > 1e-300 else 1e-300)
    h = dd
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        dd = 1.0 + aa * dd
        dd = 1.0 / (dd if abs(dd) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        h *= dd * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        dd = 1.0 + aa * dd
        dd = 1.0 / (dd if abs(dd) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        de = dd * c
        h *= de
        if abs(de - 1.0) < eps:
            return h
    raise RuntimeError("betacf did not converge")


def _betai(a, b, x):
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def t_cdf(x, nu):
    """P(T <= x) for Student t with nu degrees of freedom (normal above nu = 1e5)."""
    if not np.isfinite(x):
        return 1.0 if x > 0 else 0.0
    if nu >= 1e5:
        return norm_cdf(x)
    tail = 0.5 * _betai(nu / 2.0, 0.5, nu / (nu + x * x))
    return 1.0 - tail if x > 0 else tail


def t_sf(x, nu):
    """P(T > x), computed from the tail directly (no 1 - cdf cancellation). New in XRefAudit; reported beside the
    locked p-values, never in place of them (the locked p-values use 1 - t_cdf and underflow to 0 near 1e-16)."""
    if not np.isfinite(x):
        return 0.0 if x > 0 else 1.0
    if nu >= 1e5:
        return 0.5 * math.erfc(x / math.sqrt(2))
    tail = 0.5 * _betai(nu / 2.0, 0.5, nu / (nu + x * x))
    return tail if x > 0 else 1.0 - tail


def t_ppf(p, nu):
    """Quantile by bisection on [-60, 60] (200 halvings)."""
    lo, hi = -60.0, 60.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, nu) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
