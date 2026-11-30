"""Estimands, computed for many score columns at once (one column = one model, e.g. seed x arm).

Shapes: S (n images, k columns, C concepts) scores; L (n, C) labels in {0, 1} with NaN where a concept has no
reference label; d (n,) diagnosis, 1 = positive class (melanoma), 0 = negative class (naevus).

- W  within-class discrimination: AUROC of concept-positive vs concept-negative images among the negative class.
- O  cross-class offset: mean over the two concept strata of (AUROC of negative-class vs positive-class images - 0.5).
     O = 0 when, at a fixed concept status, the score does not depend on the diagnosis.
- DCE decision-level counterpart: at a prevalence-matched threshold, ((TPR_pos - TPR_neg) + (FPR_pos - FPR_neg)) / 2.

Ported from Paper 3's v5_lib_score.py (rank_avg_cols, auc_cols, wauc_cols, concept_metrics_cols, mset) and
v7_score_driver.rates_and_dce. Generalisations that do not change any arithmetic: the number of concepts is taken from
the arrays, and the concepts for DCE and for set means are passed as column indices instead of read from a global
concept list.
"""
import numpy as np


# ---------------------------------------------------------------- ranks and AUROC
def rank_avg_cols(x):
    """Average ranks (1-based, ties averaged) of each column of a 2-D array (vectorised, exact)."""
    x = np.asarray(x, float)
    n, k = x.shape
    order = np.argsort(x, axis=0, kind="mergesort")
    xs = np.take_along_axis(x, order, 0)
    pos = np.arange(1, n + 1, dtype=float)[:, None] * np.ones((1, k))
    neq = xs[1:] != xs[:-1]
    start = np.vstack([np.ones((1, k), bool), neq])          # first element of a tie group
    end = np.vstack([neq, np.ones((1, k), bool)])            # last element of a tie group
    first = np.maximum.accumulate(np.where(start, pos, 0.0), axis=0)
    last = np.minimum.accumulate(np.where(end, pos, n + 1.0)[::-1], axis=0)[::-1]
    out = np.empty((n, k))
    np.put_along_axis(out, order, (first + last) / 2.0, 0)
    return out


def auc_cols(pos, neg):
    """AUROC (probability a pos score exceeds a neg score, ties 1/2) for every column; pos (a,k), neg (b,k)."""
    a, b = pos.shape[0], neg.shape[0]
    if a == 0 or b == 0:
        return np.full(pos.shape[1] if pos.ndim == 2 else neg.shape[1], np.nan)
    r = rank_avg_cols(np.vstack([pos, neg]))
    return (r[:a].sum(0) - a * (a + 1) / 2) / (a * b)


def wauc_cols(pos, neg, wp, wn):
    """Weighted AUROC: pair (i, j) weighted wp_i * wn_j; columns of pos (a,k) and neg (b,k)."""
    if pos.shape[0] == 0 or neg.shape[0] == 0 or wp.sum() <= 0 or wn.sum() <= 0:
        return np.full(pos.shape[1], np.nan)
    gt = (pos[:, None, :] > neg[None, :, :]).astype(float) + 0.5 * (pos[:, None, :] == neg[None, :, :])
    w = wp[:, None] * wn[None, :]
    return (gt * w[:, :, None]).sum((0, 1)) / w.sum()


# ---------------------------------------------------------------- W and O
def concept_metrics(S, L, d, weights=None):
    """Returns dict of (k, C) arrays: within (negative class, = W), own (positive class), offset (= O).
    Weighted AUROCs if weights (n, C) is given."""
    n, k, nc = S.shape
    out = {m: np.full((k, nc), np.nan) for m in ("within", "own", "offset")}
    for j in range(nc):
        l = L[:, j]
        ok = ~np.isnan(l)
        n1, n0 = ok & (d == 0) & (l == 1), ok & (d == 0) & (l == 0)
        m1, m0 = ok & (d == 1) & (l == 1), ok & (d == 1) & (l == 0)
        s = S[:, :, j]
        if weights is None:
            f = lambda p, q: auc_cols(s[p], s[q])
        else:
            w = weights[:, j]
            f = lambda p, q: wauc_cols(s[p], s[q], w[p], w[q])
        out["within"][:, j] = f(n1, n0)
        out["own"][:, j] = f(m1, m0)
        out["offset"][:, j] = ((f(n0, m0) - 0.5) + (f(n1, m1) - 0.5)) / 2
    return out


def set_mean(v, idx):
    """NaN-mean over the concept columns idx (last axis), in the given order."""
    with np.errstate(all="ignore"):
        return np.nanmean(np.asarray(v)[..., list(idx)], axis=-1)


# ---------------------------------------------------------------- DCE
def rates_and_dce(S, L, d, concept_idx, rule="prev"):
    """Decision rates and DCE for the concept columns concept_idx; other columns stay NaN.
    rule 'prev': report when score >= the (1 - pi_c) quantile over images with a defined status; 'half': logit > 0.
    Returns (dict of (k, C) arrays: dce, tpr_n, tpr_m, fpr_n, fpr_m; counts (C, 4))."""
    n, k, nc = S.shape
    out = {x: np.full((k, nc), np.nan) for x in ("dce", "tpr_n", "tpr_m", "fpr_n", "fpr_m")}
    counts = np.zeros((nc, 4), int)
    for j in concept_idx:
        ok = ~np.isnan(L[:, j])
        if ok.sum() == 0:
            continue
        s, lab, dd = S[ok, :, j], L[ok, j] == 1, d[ok]
        if rule == "prev":
            pi = lab.mean()
            thr = np.quantile(s, 1 - pi, axis=0)
            rep = s >= thr[None, :]
        elif rule == "half":
            rep = s > 0
        else:
            raise ValueError(f"unknown rule {rule!r}")
        strata = {"tpr_n": lab & (dd == 0), "tpr_m": lab & (dd == 1), "fpr_n": ~lab & (dd == 0), "fpr_m": ~lab & (dd == 1)}
        for t, (key, msk) in enumerate(strata.items()):
            counts[j, t] = int(msk.sum())
            out[key][:, j] = rep[msk].mean(0) if msk.sum() else np.nan
        out["dce"][:, j] = ((out["tpr_m"][:, j] - out["tpr_n"][:, j]) + (out["fpr_m"][:, j] - out["fpr_n"][:, j])) / 2
    return out, counts
