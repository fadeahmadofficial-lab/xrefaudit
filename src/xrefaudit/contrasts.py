"""Contrasts: linear combinations of an estimand across models, per seed, with VC-t inference, Holm families and
classification.

A contrast spec says which quantity (O, W or DCE), which concept set (averaged), and which terms
(coefficient, architecture, arm). Example: a dose-response slope over arms R0..R150 at lambda 0, 0.5, 1, 1.5 is
terms = [(-0.6, A, 'R0'), (-0.2, A, 'R50'), (0.2, A, 'R100'), (0.6, A, 'R150')] (the least-squares slope weights).

Ported from Paper 3's p2_score.py (C, slope_terms, diff, qty, contrast_values, evaluate); same arithmetic and the
same order of operations.
"""
import numpy as np

from .estimands import set_mean
from .inference import DELTA, finalize, holm, vc_t

QKEY = {"O": "offset", "W": "within", "DCE": "dce"}


def contrast(q, terms, concepts, fam=None, delta=None, prediction=None, group="", default_delta=None):
    """q in {'O', 'W', 'DCE'}; terms: [(coef, arch, arm), ...]; concepts: names averaged; fam: Holm family name
    (None = unadjusted); delta: equivalence margin (default_delta maps quantity -> margin when delta is None)."""
    if q not in QKEY:
        raise ValueError(f"unknown quantity {q!r}")
    if delta is None:
        delta = (default_delta or {}).get(q, DELTA)
    return dict(q=q, terms=[tuple(t) for t in terms], concepts=list(concepts), fam=fam, group=group,
                prediction=prediction, delta=delta)


def slope_weights(levels):
    """Least-squares slope weights for equally weighted levels: (x - mean) / sum((x - mean)^2)."""
    x = np.asarray(list(levels.values()), float)
    c = x - x.mean()
    w = c / (c ** 2).sum()
    return dict(zip(levels, (float(v) for v in w)))


def slope_terms(arch, weights):
    return [(w, arch, a) for a, w in weights.items()]


def diff_terms(arch, a, b):
    return [(+1.0, arch, a), (-1.0, arch, b)]


def _qty(M, col, q, A, a, concept_cols, seeds):
    return set_mean(M[QKEY[q]][..., [col[(s, A, a)] for s in seeds], :], concept_cols)


def contrast_values(full, boot, col, spec, seeds, concept_index):
    """Per-seed contrast on the full pool (S,) and the bootstrap replicates of its seed mean (B,). A replicate where
    any seed is undefined is NaN (dropped by vc_t and counted)."""
    cc = [concept_index[c] for c in spec["concepts"]]
    f = sum(c * _qty(full, col, spec["q"], A, a, cc, seeds) for c, A, a in spec["terms"])
    bt = sum(c * _qty(boot, col, spec["q"], A, a, cc, seeds) for c, A, a in spec["terms"])
    with np.errstate(all="ignore"):
        mb = np.nanmean(bt, axis=1)
        mb[np.isnan(bt).any(axis=1)] = np.nan
    return np.asarray(f, float), np.asarray(mb, float)


def evaluate(full, boot, col, specs, families, seeds, concept_index, seed_stable_min=6):
    """specs: {id: spec}; families: {name: [ids]} (Holm within each). Returns {id: statistics + class}."""
    res = {}
    for cid, spec in specs.items():
        f, mb = contrast_values(full, boot, col, spec, seeds, concept_index)
        if not np.all(np.isfinite(f)):
            raise RuntimeError(f"{cid}: undefined on the full pool")
        st = vc_t(f, mb, spec["delta"])
        st.update(id=cid, family=spec["fam"], group=spec["group"], quantity=spec["q"], concepts=spec["concepts"],
                  terms=[[c, A, a] for c, A, a in spec["terms"]], delta=spec["delta"], prediction=spec["prediction"],
                  n_boot_nan=int((~np.isfinite(mb)).sum()))
        st["p0_used"], st["p_eq_used"] = st["p0"], st["p_eq"]
        res[cid] = st
    for fam, ids in families.items():
        p0a, peqa = holm([res[k]["p0"] for k in ids]), holm([res[k]["p_eq"] for k in ids])
        for i, k in enumerate(ids):
            res[k]["p0_used"], res[k]["p_eq_used"] = float(p0a[i]), float(peqa[i])
    for k, st in res.items():
        st["class"], st["detail"] = finalize(st, st["family"] in families, seed_stable_min)
    return res
