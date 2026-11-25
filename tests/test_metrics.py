"""Unit tests of the evaluation metrics."""
import pytest

from drowsiness.metrics import match_intervals, overlaps, prf, wilson_interval


def test_overlap_with_and_without_tolerance():
    assert overlaps((5, 7), (6, 8))
    assert not overlaps((5, 7), (8, 9))
    assert overlaps((5, 7), (8, 9), tolerance_s=1.5)


def test_matching_is_one_to_one():
    ref_hits, det_hits = match_intervals([(5, 8), (20, 22)], [(5.5, 7), (30, 31)], 0.5)
    assert ref_hits == [True, False] and det_hits == [True, False]
    ref_hits, det_hits = match_intervals([(5, 6), (6.2, 7)], [(5.5, 6.5)], 0.0)
    assert sum(ref_hits) == 1 and sum(det_hits) == 1          # one detection cannot match two references


def test_hits_keep_the_order_of_the_input():
    ref_hits, det_hits = match_intervals([(20, 22), (5, 8)], [(30, 31), (5.5, 7)], 0.5)
    assert ref_hits == [False, True]
    assert det_hits == [False, True]


def test_empty_inputs():
    assert match_intervals([], []) == ([], [])
    assert match_intervals([(1, 2)], []) == ([False], [])
    assert match_intervals([], [(1, 2)]) == ([], [False])


def test_precision_recall_f1():
    p, r, f = prf(8, 2, 4)
    assert p == pytest.approx(0.8) and r == pytest.approx(8 / 12) and f == pytest.approx(16 / 22)
    assert prf(0, 0, 0) == (None, None, None)
    assert prf(0, 3, 0)[0] == 0.0 and prf(0, 3, 0)[1] is None


def test_f1_matches_scikit_learn_definition_on_a_small_example():
    # y_true / y_pred example: tp 3, fp 1, fn 2 -> precision 0.75, recall 0.6, f1 = 2*0.75*0.6/(0.75+0.6)
    p, r, f = prf(3, 1, 2)
    assert f == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))


def test_precision_recall_f1_agree_with_scikit_learn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    # frame-like labels: 1 = event; compare our counts-based formulas with scikit-learn's
    y_true = [1] * 12 + [0] * 20
    y_pred = [1] * 9 + [0] * 3 + [1] * 4 + [0] * 16        # tp 9, fn 3, fp 4
    p, r, f = prf(9, 4, 3)
    assert p == pytest.approx(sklearn_metrics.precision_score(y_true, y_pred))
    assert r == pytest.approx(sklearn_metrics.recall_score(y_true, y_pred))
    assert f == pytest.approx(sklearn_metrics.f1_score(y_true, y_pred))


def test_wilson_interval():
    low, high = wilson_interval(7, 7)
    assert high == pytest.approx(1.0) and 0.55 < low < 0.70       # 7 of 7 is not "certainly 100 %"
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.404, abs=0.01) and high == pytest.approx(0.596, abs=0.01)
    assert wilson_interval(0, 0) == (None, None)
