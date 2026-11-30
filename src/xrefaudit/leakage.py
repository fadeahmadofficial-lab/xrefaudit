"""Leakage audit: evaluation images that duplicate training images, and how far the screening can be trusted.

Steps, in the order a study uses them:
  id_linkage           exclusions by a shared patient or lesion identifier
  nearest_neighbours   candidate pairs by cosine similarity of image embeddings (the embeddings, e.g. DINOv2, are
                       computed outside the package; any (n, d) array works)
  blind_sheet          the candidate pairs in random order with sides swapped at random and no similarity shown,
                       for blinded judging by a human and, independently, by a second reader (human or AI)
  agreement            percent agreement, Cohen's kappa, PABAK and the prevalence and bias indices between two
                       readers' decisions, with an optional bootstrap interval over pairs
  compare_exclusions   two exclusion lists (e.g. with and without the AI reader's flags) for the sensitivity
                       analysis: rerun the study on each list and report both

What the module cannot do: say which reader is right where they disagree, or find duplicates the embedding does not
rank highly. The cut-offs (k, similarity threshold) are study decisions and must be fixed before judging.
"""
import numpy as np


def id_linkage(eval_ids, eval_keys, train_keys):
    """Evaluation images whose key (patient or lesion id; None = unknown) occurs among the training keys.
    Returns the sorted list of excluded evaluation ids."""
    tk = {k for k in train_keys if k is not None}
    return sorted(i for i, k in zip(eval_ids, eval_keys) if k is not None and k in tk)


def nearest_neighbours(eval_emb, train_emb, k=5, threshold=None):
    """Cosine similarity of every evaluation embedding to every training embedding (rows L2-normalised here).
    Returns a list of (eval index, train index, similarity), the k most similar per evaluation image, optionally
    only those at or above threshold, sorted by similarity, highest first."""
    E = np.asarray(eval_emb, float)
    T = np.asarray(train_emb, float)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    sim = E @ T.T
    k = min(k, T.shape[0])
    top = np.argsort(-sim, axis=1, kind="mergesort")[:, :k]
    out = [(i, int(j), float(sim[i, j])) for i in range(E.shape[0]) for j in top[i]
           if threshold is None or sim[i, j] >= threshold]
    return sorted(out, key=lambda x: (-x[2], x[0], x[1]))


def blind_sheet(pairs, seed):
    """pairs: list of (eval id, train id). Returns rows (pair number, left id, right id) in random order with sides
    swapped at random, and the key {pair number: (eval id, train id)} to keep away from the readers."""
    rs = np.random.RandomState(seed)
    order = rs.permutation(len(pairs))
    rows, key = [], {}
    for n, i in enumerate(order, start=1):
        e, t = pairs[i]
        rows.append((n, t, e) if rs.rand() < 0.5 else (n, e, t))
        key[n] = (e, t)
    return rows, key


def _table(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    if a.shape != b.shape or not np.isin(a, (0, 1)).all() or not np.isin(b, (0, 1)).all():
        raise ValueError("decisions must be two equal-length 0/1 arrays")
    return (int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum()),
            int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum()))


def agreement_from_table(n11, n10, n01, n00):
    """Two readers' 2 x 2 table (reader A first: n10 = A yes, B no). Percent agreement, Cohen's kappa, PABAK
    (= 2 p_o - 1), prevalence index |n11 - n00| / n and bias index |n10 - n01| / n."""
    n = n11 + n10 + n01 + n00
    po = (n11 + n00) / n
    pa, pb = (n11 + n10) / n, (n11 + n01) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return dict(n=n, table=(n11, n10, n01, n00), percent=100 * po, kappa=kappa, pabak=2 * po - 1,
                prevalence_index=abs(n11 - n00) / n, bias_index=abs(n10 - n01) / n)


def agreement(a, b, n_boot=0, seed=0):
    """Agreement between two readers' 0/1 decisions on the same pairs; with n_boot > 0, percentile 95% intervals
    from resampling pairs."""
    out = agreement_from_table(*_table(a, b))
    if n_boot:
        a, b = np.asarray(a, int), np.asarray(b, int)
        rs = np.random.RandomState(seed)
        reps = {k: [] for k in ("percent", "kappa", "pabak")}
        for _ in range(n_boot):
            i = rs.randint(0, len(a), len(a))
            r = agreement_from_table(*_table(a[i], b[i]))
            for k in reps:
                reps[k].append(r[k])
        out["ci95"] = {k: tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5])) for k, v in reps.items()}
    return out


def compare_exclusions(list_a, list_b):
    """Two exclusion lists: shared, only in A, only in B, and their Jaccard index."""
    A, B = set(list_a), set(list_b)
    u = A | B
    return dict(both=sorted(A & B), only_a=sorted(A - B), only_b=sorted(B - A),
                jaccard=len(A & B) / len(u) if u else 1.0)
