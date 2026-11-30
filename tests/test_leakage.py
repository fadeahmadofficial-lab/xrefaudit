"""Leakage-audit module: by-hand values, the Paper 3 Phase 2 agreement figures from their recorded 2 x 2 table, and
the retrieval and blinding helpers on synthetic data."""
import numpy as np
import pytest

from xrefaudit.leakage import (agreement, agreement_from_table, blind_sheet, compare_exclusions, id_linkage,
                               nearest_neighbours)


def test_agreement_reproduces_the_recorded_phase2_figures():
    """v9/phase2_log.md: author+/AI+ 17, author+/AI- 0, author-/AI+ 94, author-/AI- 1,241 -> 93.05%, kappa 0.249,
    PABAK 0.861 (n = 1,352)."""
    r = agreement_from_table(17, 0, 94, 1241)
    assert r["n"] == 1352
    assert round(r["percent"], 2) == 93.05 and round(r["kappa"], 3) == 0.249 and round(r["pabak"], 3) == 0.861


def test_agreement_by_hand_and_from_arrays():
    a = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 0])
    b = np.array([1, 0, 0, 0, 1, 1, 0, 0, 1, 0])
    r = agreement(a, b)
    # table (3, 1, 1, 5); po = 0.8; pa = 0.4, pb = 0.4; pe = 0.16 + 0.36 = 0.52; kappa = 0.28 / 0.48
    assert r["table"] == (3, 1, 1, 5) and abs(r["kappa"] - 0.28 / 0.48) < 1e-12 and abs(r["pabak"] - 0.6) < 1e-12
    assert abs(r["prevalence_index"] - 0.2) < 1e-12 and r["bias_index"] == 0.0
    rb = agreement(a, b, n_boot=200, seed=1)
    lo, hi = rb["ci95"]["percent"]
    assert lo <= 80.0 <= hi
    with pytest.raises(ValueError):
        agreement([0, 2], [0, 1])


def test_id_linkage_and_exclusion_comparison():
    assert id_linkage(["e1", "e2", "e3"], ["P1", None, "P9"], ["P9", "P2", None]) == ["e3"]
    c = compare_exclusions(["a", "b", "c"], ["b", "c", "d"])
    assert c["both"] == ["b", "c"] and c["only_a"] == ["a"] and c["only_b"] == ["d"] and abs(c["jaccard"] - 0.5) < 1e-12


def test_nearest_neighbours_finds_planted_duplicates():
    rs = np.random.RandomState(0)
    train = rs.randn(200, 32)
    dup = [5, 77, 150]
    ev = np.vstack([train[dup] + 0.01 * rs.randn(3, 32), rs.randn(20, 32)])
    hits = nearest_neighbours(ev, train, k=1, threshold=0.95)
    assert [(i, j) for i, j, _ in hits] == [(0, 5), (1, 77), (2, 150)] or sorted((i, j) for i, j, _ in hits) == [
        (0, 5), (1, 77), (2, 150)]


def test_blind_sheet_hides_order_and_side_and_keeps_a_key():
    pairs = [(f"e{i}", f"t{i}") for i in range(50)]
    rows, key = blind_sheet(pairs, seed=3)
    assert sorted(key.values()) == sorted(pairs)
    assert [n for n, _, _ in rows] == list(range(1, 51))
    left_is_eval = sum(l.startswith("e") for _, l, _ in rows)
    assert 10 < left_is_eval < 40                              # sides swapped at random
    assert [key[n] for n, _, _ in rows] != pairs               # order shuffled
