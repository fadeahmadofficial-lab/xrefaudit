"""Reader-floor analysis: model scores compared with a held-out panel of readers on equal terms.

For a multi-reader reference, each image's reads are split many times at random into a reference part (here 3
reads, majority label R; ties undefined) and a score part (the remaining k_i reads, share s). In each split the
readers' own share s is one "detector"; each model column is another. To compare them at the same resolution, a
model column is reliability-matched: an isotonic fit of s on the model score gives p_hat_i, and image i is given
the distribution of the share of k_i Bernoulli(p_hat_i) reads (reliability_dist). Offsets O (as in estimands) and
decision-level DCE are then computed exactly from these score distributions, under image-bootstrap weights W, and
averaged over the splits. The diagnosis is never used to build the scores.

Ported from Paper 3's v8_floor.py (partitions_ref, split, splits_ref3, make_grid, grid_index, isotonic,
reliability_dist, point_dist, offsets_dist, dce_from_rep, run_partitions). Same draws and arithmetic; the one
generalisation is that the number of concepts is read from the arrays instead of being fixed at 3. The kinds used
only in v8's sensitivity analyses (raw, resolution-matched and tie-broken scores) are not ported.
"""
import itertools
import time
from math import comb

import numpy as np


# ---------------------------------------------------------------- data
def make_data(d, reads, ext, X, L_full=None):
    """d (n,) 0/1; reads, ext: per image (n_i, C) arrays (0/1 reads; extent > 0 exactly where marked);
    X (n, k, C) model scores. Checks every input and returns the analysis dict."""
    d = np.asarray(d, int)
    n = len(d)
    C = X.shape[2]
    if not (len(reads) == len(ext) == n == X.shape[0]):
        raise RuntimeError("Input shapes are inconsistent.")
    if set(np.unique(d)) - {0, 1}:
        raise RuntimeError("Diagnosis must be 0 (naevus) or 1 (melanoma).")
    for i in range(n):
        r, e = np.asarray(reads[i], float), np.asarray(ext[i], float)
        if r.ndim != 2 or r.shape[1] != C or r.shape != e.shape:
            raise RuntimeError(f"Image {i}: reads and extents must be (n_i, {C}) and equal in shape.")
        if len(r) < 4:
            raise RuntimeError(f"Image {i} has {len(r)} reads; the 3-read design needs at least 4.")
        if not np.isin(r, (0.0, 1.0)).all():
            raise RuntimeError(f"Image {i}: a read is missing or not 0/1.")
        if not np.isfinite(e).all() or (e < 0).any():
            raise RuntimeError(f"Image {i}: an extent is missing or negative.")
        if ((r == 1) != (e > 0)).any():
            raise RuntimeError(f"Image {i}: a read is marked with extent 0, or unmarked with extent > 0.")
    if not np.isfinite(X).all():
        raise RuntimeError("A model score is missing or not finite.")
    return dict(d=d, reads=[np.asarray(r, float) for r in reads], ext=[np.asarray(e, float) for e in ext],
                X=np.asarray(X, float), L_full=L_full, counts=np.array([len(r) for r in reads]))


# ---------------------------------------------------------------- partitions
def partitions_ref(counts, M, seed, ref_size=3):
    """(M, n) indices into itertools.combinations(range(n_i), ref_size); drawn partition-major, image-minor."""
    rs = np.random.RandomState(seed)
    combos = {k: list(itertools.combinations(range(k), ref_size)) for k in sorted(set(int(c) for c in counts))}
    P = np.empty((M, len(counts)), np.int64)
    for m in range(M):
        for i, k in enumerate(counts):
            P[m, i] = rs.randint(len(combos[int(k)]))
    return P, combos


def split(D, ref_sets):
    """ref_sets: per image the tuple of reference read indices. Returns R (n, C; NaN = tie), s (n, C) share of the
    score reads, e (n, C) their mean extent, k (n,) number of score reads."""
    n = len(D["d"])
    C = D["reads"][0].shape[1]
    R, s, e, k = np.full((n, C), np.nan), np.empty((n, C)), np.empty((n, C)), np.empty(n, int)
    for i in range(n):
        ni = len(D["reads"][i])
        A = sorted(int(x) for x in ref_sets[i])
        B = [x for x in range(ni) if x not in A]
        if not A or not B or len(set(A)) != len(A) or sorted(A + B) != list(range(ni)):
            raise RuntimeError(f"Partition of image {i} is not a disjoint, complete split of its reads.")
        qa = D["reads"][i][A].mean(0)
        R[i] = np.where(qa > 0.5, 1.0, np.where(qa < 0.5, 0.0, np.nan))
        s[i] = D["reads"][i][B].mean(0)
        e[i] = D["ext"][i][B].mean(0)
        k[i] = len(B)
    return dict(R=R, s=s, e=e, k=k)


def splits_ref(D, P, combos):
    """The splits for partition indices P (M, n) from partitions_ref."""
    return [split(D, [combos[int(D["counts"][i])][P[m, i]] for i in range(len(D["d"]))]) for m in range(len(P))]


# ---------------------------------------------------------------- score distributions
def make_grid(kmax):
    """All attainable shares x / k, k = 1..kmax, rounded to 12 decimals and sorted."""
    return np.unique(np.round([x / k for k in range(1, kmax + 1) for x in range(k + 1)], 12))


def grid_index(v, grid):
    idx = np.searchsorted(grid, np.round(v, 12))
    if (idx >= len(grid)).any() or not np.allclose(grid[np.minimum(idx, len(grid) - 1)], v, atol=1e-9):
        raise RuntimeError("A reader share is not on the share grid.")
    return idx


def isotonic(x, y):
    """Least-squares non-decreasing fit of y on x (PAVA); tied x values are pooled first (one block each)."""
    o = np.argsort(x, kind="mergesort")
    xs, ys = x[o], y[o]
    starts = np.r_[0, np.nonzero(np.diff(xs))[0] + 1]
    wsum = np.diff(np.r_[starts, len(xs)]).astype(float)
    vals = list(np.add.reduceat(ys, starts) / wsum)
    w = list(wsum)
    size = [1] * len(vals)
    V, W, S = [], [], []
    for v, ww, sz in zip(vals, w, size):
        V.append(v); W.append(ww); S.append(sz)
        while len(V) > 1 and V[-2] > V[-1] + 1e-15:
            nw = W[-2] + W[-1]
            V[-2:] = [(V[-2] * W[-2] + V[-1] * W[-1]) / nw]
            W[-2:] = [nw]
            S[-2:] = [S[-2] + S[-1]]
    group_fit = np.repeat(V, S)                      # one value per tied-x group
    fit_sorted = np.repeat(group_fit, np.diff(np.r_[starts, len(xs)]))
    out = np.empty(len(x))
    out[o] = fit_sorted
    return out


def reliability_dist(X, s, k, grid):
    """X (n, c) model scores, s (n,) reader share, k (n,) score reads. For each column: p_hat = isotonic fit of s on
    the column; image i gets the distribution of the share of k_i Bernoulli(p_hat_i) reads, on the grid.
    Returns (n, c, G) and p_hat (n, c). The diagnosis is not used."""
    n, c = X.shape
    ph = np.stack([isotonic(X[:, j], s) for j in range(c)], 1).clip(0.0, 1.0)
    P = np.zeros((n, c, len(grid)))
    for kk in np.unique(k):
        rows = np.where(k == kk)[0]
        for x in range(kk + 1):
            g = grid_index(np.array([x / kk]), grid)[0]
            P[rows, :, g] += comb(int(kk), x) * ph[rows] ** x * (1 - ph[rows]) ** (kk - x)
    return P, ph


def point_dist(v, grid):
    """Point-mass distributions (n, 1, G) at the shares v (n,)."""
    P = np.zeros((len(v), 1, len(grid)))
    P[np.arange(len(v)), 0, grid_index(v, grid)] = 1.0
    return P


# ---------------------------------------------------------------- weighted offsets and DCE
def _masks(R, d):
    return {(r, g): (R == r) & (d == g) for r in (0.0, 1.0) for g in (0, 1)}


def offsets_dist(P, R, d, W):
    """Expected offset O for score distributions P (n, c, G) against reference labels R (n,), image weights W (B, n).
    AUROC(naevi > melanomas | r) = sum_g Pbar_naevi(g) [Fbar_mel(< g) + 1/2 Pbar_mel(g)]. Returns (B, c)."""
    n, c, G = P.shape
    Pf = P.reshape(n, c * G)
    parts = []
    for r in (0.0, 1.0):
        mk = _masks(R, d)
        Wn, Wm = W * mk[(r, 0)][None, :], W * mk[(r, 1)][None, :]
        sn, sm = Wn.sum(1), Wm.sum(1)
        with np.errstate(all="ignore"):
            An = (Wn @ Pf).reshape(-1, c, G) / sn[:, None, None]
            Am = (Wm @ Pf).reshape(-1, c, G) / sm[:, None, None]
        below = np.cumsum(Am, 2) - Am
        parts.append((An * (below + 0.5 * Am)).sum(2) - 0.5)
    return (parts[0] + parts[1]) / 2


def dce_from_rep(rep, R, d, W):
    """rep (n, c) reporting probabilities; DCE = ((TPR_m - TPR_n) + (FPR_m - FPR_n)) / 2, weighted. (B, c)."""
    mk = _masks(R, d)
    rate = {}
    with np.errstate(all="ignore"):
        for key, msk in mk.items():
            Wk = W * msk[None, :]
            rate[key] = (Wk @ rep) / Wk.sum(1)[:, None]
    return ((rate[(1.0, 1)] - rate[(1.0, 0)]) + (rate[(0.0, 1)] - rate[(0.0, 0)])) / 2


# ---------------------------------------------------------------- one analysis over a set of splits
KINDS = ("reader", "rel", "dce")


def run_partitions(D, parts, W, kinds, label="", log_every=20, log=print):
    """For every split and concept compute the requested kinds under weights W (B, n); row 0 of W must be the full
    data (all ones). kinds, subset of:
      'reader'  the readers' share (point-mass distributions), offset
      'rel'     every model column, reliability-matched, offset
      'dce'     DCE at the prevalence-matched threshold: column 0 the readers, then every model column
    Returns {kind: (B, cols, C)} averaged over splits and {kind: (M, cols, C)} full-data values per split."""
    bad = set(kinds) - set(KINDS)
    if bad:
        raise ValueError(f"unknown kinds {sorted(bad)}")
    d = D["d"]
    C = D["X"].shape[2]
    kmax = max(int(p["k"].max()) for p in parts)
    grid = make_grid(kmax)
    M = len(parts)
    acc, full = {}, {}
    t0 = time.time()
    for m, p in enumerate(parts):
        R_all = p["R"]
        for j in range(C):
            R, s, k = R_all[:, j], p["s"][:, j], p["k"]
            X = D["X"][:, :, j]
            res = {}
            if "reader" in kinds:
                res["reader"] = offsets_dist(point_dist(s, grid), R, d, W)
            if "rel" in kinds or "dce" in kinds:
                Pm, _ = reliability_dist(X, s, k, grid)
                if "rel" in kinds:
                    res["rel"] = offsets_dist(Pm, R, d, W)
            if "dce" in kinds:
                ok = ~np.isnan(R)
                pi = float((R[ok] == 1).mean())
                thr = float(np.quantile(s[ok], 1 - pi))
                reach = grid >= thr - 1e-9
                rep = np.concatenate([(s >= thr - 1e-9).astype(float)[:, None], Pm[:, :, reach].sum(2)], 1)
                res["dce"] = dce_from_rep(rep, R, d, W)
            for key, v in res.items():
                if key not in acc:
                    acc[key] = np.zeros((W.shape[0], v.shape[1], C))
                    full[key] = np.zeros((M, v.shape[1], C))
                acc[key][:, :, j] += v
                full[key][m, :, j] = v[0]
        if label and (m + 1) % log_every == 0:
            log(f"   {label}: partition {m + 1}/{M} ({time.time() - t0:.0f} s)")
    for key in full:
        if np.isnan(full[key]).any():
            raise RuntimeError(f"{label}: an empty stratum on the full data ({key}); the analysis stops here.")
    return {k: v / M for k, v in acc.items()}, full
