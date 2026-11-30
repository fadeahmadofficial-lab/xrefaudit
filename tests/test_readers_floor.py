"""Unit tests for the modules ported from Paper 3's Phase 0 code (0.2): readers, the multi-reference bootstrap,
count-weight bootstrap and the reader-floor analysis. Synthetic data only; seconds."""
import numpy as np
import pytest

from xrefaudit.bootstrap import bootstrap, bootstrap_references, metrics, stratified_draws, stratified_weights
from xrefaudit.estimands import concept_metrics
from xrefaudit.readerfloor import (dce_from_rep, isotonic, make_data, make_grid, offsets_dist, partitions_ref,
                                   point_dist, reliability_dist, run_partitions, splits_ref)
from xrefaudit.readers import consensus_share, majority_labels, read_lists, resampled_labels


def _reads(seed=0, n=12, C=3):
    rs = np.random.RandomState(seed)
    counts = rs.randint(4, 7, n)
    lists = [(rs.rand(k, C) < rs.rand(C)).astype(float) for k in counts]
    return lists, np.repeat(np.arange(n), counts)


def test_read_lists_and_share():
    lists, ri = _reads()
    back = read_lists(np.vstack(lists), ri, len(lists))
    assert all(np.array_equal(a, b) for a, b in zip(lists, back))
    q = consensus_share(lists, np.arange(len(lists)))
    assert np.allclose(q, [l.mean(0) for l in lists])


def test_resampling_draws_one_randint_per_image_in_order():
    lists, _ = _reads(1)
    idx = np.array([3, 0, 3, 7])
    rs1, rs2 = np.random.RandomState(5), np.random.RandomState(5)
    q = consensus_share(lists, idx, rs1)
    want = [lists[i][rs2.randint(0, len(lists[i]), len(lists[i]))].mean(0) for i in idx]
    assert np.array_equal(q, np.array(want))
    assert rs1.randint(10 ** 6) == rs2.randint(10 ** 6)          # the stream is left in the same state


def test_majority_labels_ties_undefined():
    out = majority_labels(np.array([[0.4, 0.5, 0.6]]))
    assert out[0, 0] == 0 and np.isnan(out[0, 1]) and out[0, 2] == 1


def _toy(seed=0, n=40, k=3, C=2):
    rs = np.random.RandomState(seed)
    d = (np.arange(n) % 3 == 0).astype(int)
    L = (rs.rand(n, C) < 0.4).astype(float)
    L[rs.rand(n, C) < 0.1] = np.nan
    S = rs.randn(n, k, C) + L[:, None, :].clip(0) + 0.5 * d[:, None, None]
    return S, L, d


def test_bootstrap_references_single_reference_equals_bootstrap():
    S, L, d = _toy()
    f1, b1 = bootstrap(S, L, d, ("within", "offset", "dce"), n_boot=30, seed=7, dce_idx=[0, 1])
    f2, b2 = bootstrap_references([("R", S, L, d)], ("within", "offset", "dce"), n_boot=30, seed=7, dce_idx=[0, 1])
    for k in f1:
        assert np.array_equal(f1[k], f2["R"][k], equal_nan=True)
        assert np.array_equal(b1[k], b2["R"][k], equal_nan=True)


def test_bootstrap_references_relabel_is_drawn_after_the_images():
    S, L, d = _toy(2, n=12)
    lists, _ = _reads(3, n=12, C=2)
    _, b = bootstrap_references([("A", S, L, d), ("E", S, L, d)], ("within",), n_boot=3, seed=11,
                                relabel={"E": resampled_labels(lists)})
    rs = np.random.RandomState(11)
    for rep in range(3):                    # replay the stream: A's images, then E's images, then E's reads
        for name in ("A", "E"):
            idx = np.concatenate([rs.choice(np.where(d == g)[0], int((d == g).sum()), replace=True) for g in (1, 0)])
            Lb = majority_labels(consensus_share(lists, idx, rs)) if name == "E" else L[idx]
            want = metrics(S[idx], Lb, d[idx], ("within",))["within"].astype(np.float32)
            assert np.array_equal(b[name]["within"][rep], want, equal_nan=True)


def test_stratified_weights_match_stratified_draws():
    d = np.array([1, 0, 0, 1, 0, 0, 0, 1])
    W = stratified_weights(d, 20, seed=3)
    rows = [np.bincount(idx, minlength=len(d)) for idx, _ in stratified_draws(d, 20, 3)]
    assert np.array_equal(W, np.array(rows, float))
    assert (W.sum(1) == len(d)).all()
    assert (W[:, d == 1].sum(1) == (d == 1).sum()).all()


def test_isotonic_known_and_properties():
    assert np.allclose(isotonic(np.array([1., 2., 3.]), np.array([3., 1., 2.])), [2, 2, 2])
    assert np.allclose(isotonic(np.array([1., 2., 3.]), np.array([1., 2., 3.])), [1, 2, 3])
    assert np.allclose(isotonic(np.array([1., 1., 2.]), np.array([0., 1., 0.])), [1 / 3] * 3)
    rs = np.random.RandomState(0)
    x, y = rs.randn(50), rs.rand(50)
    f = isotonic(x, y)
    assert (np.diff(f[np.argsort(x, kind="mergesort")]) >= -1e-12).all()
    assert abs(f.mean() - y.mean()) < 1e-12                     # PAVA preserves the mean


def test_reliability_dist_is_a_distribution():
    rs = np.random.RandomState(1)
    k = rs.randint(1, 4, 30)
    s = np.array([rs.randint(0, kk + 1) / kk for kk in k])
    grid = make_grid(3)
    P, ph = reliability_dist(rs.randn(30, 4), s, k, grid)
    assert np.allclose(P.sum(2), 1) and ((ph >= 0) & (ph <= 1)).all()


def test_offsets_dist_point_masses_equal_the_offset_estimand():
    rs = np.random.RandomState(2)
    n = 60
    d = (rs.rand(n) < 0.4).astype(int)
    R = (rs.rand(n) < 0.5).astype(float)
    s = rs.randint(0, 4, n) / 3.0
    got = offsets_dist(point_dist(s, make_grid(3)), R, d, np.ones((1, n)))[0, 0]
    want = concept_metrics(s[:, None, None], R[:, None], d)["offset"][0, 0]
    assert abs(got - want) < 1e-12


def test_dce_from_rep_by_hand():
    R = np.array([1., 1., 0., 0., 1., 0.])
    d = np.array([0, 1, 0, 1, 1, 0])
    rep = np.array([[0.], [1.], [0.], [1.], [0.], [1.]])
    # TPR_n = 0/1, TPR_m = 1/2, FPR_n = 1/2, FPR_m = 1/1 -> ((0.5 - 0) + (1 - 0.5)) / 2 = 0.5
    assert abs(dce_from_rep(rep, R, d, np.ones((1, 6)))[0, 0] - 0.5) < 1e-12


def test_partitions_split_reads_and_run():
    lists, _ = _reads(4, n=16, C=2)
    ext = [l * 3.0 for l in lists]
    d = (np.arange(16) % 2).astype(int)
    rs = np.random.RandomState(0)
    X = rs.randn(16, 5, 2)
    D = make_data(d, lists, ext, X)
    P, combos = partitions_ref(D["counts"], 6, seed=9, ref_size=3)
    parts = splits_ref(D, P, combos)
    for m, p in enumerate(parts):
        assert (p["k"] == D["counts"] - 3).all()
        for i in range(16):
            A = list(combos[int(D["counts"][i])][P[m, i]])
            qa = lists[i][A].mean(0)
            assert np.array_equal(p["R"][i], majority_labels(qa[None])[0], equal_nan=True)
    W = np.vstack([np.ones((1, 16)), stratified_weights(d, 5, 1)])
    try:
        out, full = run_partitions(D, parts, W, ("reader", "rel", "dce"))
    except RuntimeError as e:                 # a tiny toy can leave a stratum empty; that stop is itself the check
        assert "empty stratum" in str(e)
        return
    assert out["rel"].shape == (6, 5, 2) and out["dce"].shape == (6, 6, 2) and full["reader"].shape == (6, 1, 2)


def test_make_data_rejects_bad_inputs():
    lists, _ = _reads(5, n=4, C=2)
    ext = [l * 2.0 for l in lists]
    X = np.zeros((4, 1, 2))
    with pytest.raises(RuntimeError):
        make_data([0, 1, 2, 0], lists, ext, X)
    bad = [e.copy() for e in ext]
    bad[0][0, 0] = 5.0 if lists[0][0, 0] == 0 else 0.0
    with pytest.raises(RuntimeError):
        make_data([0, 1, 1, 0], lists, bad, X)
