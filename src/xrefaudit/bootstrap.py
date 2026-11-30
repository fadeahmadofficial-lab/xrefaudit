"""Image bootstrap, stratified by diagnosis.

Per replicate, the positive-class images, then the negative-class images, are drawn with replacement within their
class from one numpy RandomState stream. Replicate metric arrays are stored as float32 (as in Paper 3's v7 driver),
so that results reproduce bit for bit.

Ported from Paper 3's p2_score.py (metrics, strat_draws, bootstrap).
"""
import time

import numpy as np

from .estimands import concept_metrics, rates_and_dce

N_BOOT, BOOT_SEED = 5000, 20261111
QUANTITIES = ("offset", "within", "dce")


def metrics(S, L, d, need, dce_idx=()):
    """need: subset of {'offset', 'within', 'dce'}. dce_idx: concept columns for DCE."""
    bad = set(need) - set(QUANTITIES)
    if bad:
        raise ValueError(f"unknown quantities {sorted(bad)}")
    out = {}
    if "offset" in need or "within" in need:
        m = concept_metrics(S, L, d)
        for k in ("offset", "within"):
            if k in need:
                out[k] = m[k]
    if "dce" in need:
        out["dce"] = rates_and_dce(S, L, d, dce_idx, "prev")[0]["dce"]
    return out


def stratified_draws(d, n_boot, seed):
    """Yields (row indices, None): per replicate, positives (d == 1) then negatives, each with replacement within class."""
    rs = np.random.RandomState(seed)
    groups = [np.where(d == g)[0] for g in (1, 0)]
    for _ in range(n_boot):
        yield np.concatenate([rs.choice(g, len(g), replace=True) for g in groups]), None


def bootstrap(S, L, d, need, n_boot=N_BOOT, seed=BOOT_SEED, draws=None, dce_idx=(), log_every=0, log=print):
    """full: {quantity: (k, C)}; boot: {quantity: (B, k, C) float32}.
    draws: optional iterable of (rows, labels or None), e.g. to resample reader labels as well as images."""
    full = metrics(S, L, d, need, dce_idx)
    boot = {k: np.full((n_boot,) + v.shape, np.nan, np.float32) for k, v in full.items()}
    t0 = time.time()
    it = stratified_draws(d, n_boot, seed) if draws is None else draws
    for b, (idx, Lb) in enumerate(it):
        if b >= n_boot:
            break
        m = metrics(S[idx], L[idx] if Lb is None else Lb, d[idx], need, dce_idx)
        for k, v in m.items():
            boot[k][b] = v
        if log_every and (b + 1) % log_every == 0:
            log(f"   bootstrap {b + 1}/{n_boot} ({time.time() - t0:.0f} s)")
    return full, boot


def bootstrap_references(refs, need, n_boot=N_BOOT, seed=BOOT_SEED, dce_idx=(), relabel=None, log_every=0,
                         log=print):
    """Image bootstrap over several references from one RandomState stream.

    refs: list of (name, S, L, d), in the order the draws are made within each replicate. Per replicate and
    reference: positives then negatives are drawn with replacement within class; then, if relabel has an entry for
    the reference, relabel[name](rows, rs) returns that replicate's labels (e.g. readers.resampled_labels, which
    resamples each drawn image's reads); otherwise the labels are L[rows].
    Returns full {name: {quantity: (k, C)}} and boot {name: {quantity: (B, k, C) float32}}.
    Ported from Paper 3's v7_score_driver.run_bootstrap (same draws, same order)."""
    relabel = relabel or {}
    full, boot = {}, {}
    for name, S, L, d in refs:
        full[name] = metrics(S, L, d, need, dce_idx)
        boot[name] = {k: np.full((n_boot,) + v.shape, np.nan, np.float32) for k, v in full[name].items()}
    rs = np.random.RandomState(seed)
    t0 = time.time()
    for b in range(n_boot):
        for name, S, L, d in refs:
            idx = np.concatenate([rs.choice(np.where(d == g)[0], int((d == g).sum()), replace=True) for g in (1, 0)])
            Lb = relabel[name](idx, rs) if name in relabel else L[idx]
            m = metrics(S[idx], Lb, d[idx], need, dce_idx)
            for k, v in m.items():
                boot[name][k][b] = v
        if log_every and (b + 1) % log_every == 0:
            log(f"   bootstrap {b + 1}/{n_boot} ({time.time() - t0:.0f} s)")
    return full, boot


def stratified_weights(d, n_boot, seed=BOOT_SEED):
    """The stratified image bootstrap as count weights (n_boot, n): per replicate, positives then negatives drawn
    with replacement within class from one RandomState; W[b, i] = times image i was drawn.
    Ported from Paper 3's v8_floor.boot_weights."""
    rs = np.random.RandomState(seed)
    pos, neg = np.where(d == 1)[0], np.where(d == 0)[0]
    W = np.zeros((n_boot, len(d)))
    for b in range(n_boot):
        idx = np.concatenate([rs.choice(pos, len(pos), replace=True), rs.choice(neg, len(neg), replace=True)])
        W[b] = np.bincount(idx, minlength=len(d))
    return W
