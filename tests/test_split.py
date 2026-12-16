import numpy as np
import pytest
from sklearn.model_selection import KFold

from cvfold import kfold_indices, leave_one_out, stratified_kfold_indices


def test_kfold_covers_every_sample_exactly_once_in_test():
    folds = list(kfold_indices(23, n_splits=5))
    assert len(folds) == 5
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested.tolist()) == list(range(23))
    for train, test in folds:
        assert len(set(train) & set(test)) == 0
        assert len(train) + len(test) == 23


def test_kfold_matches_sklearn_without_shuffle():
    mine = [(train.tolist(), test.tolist()) for train, test in kfold_indices(20, n_splits=4)]
    reference = [(train.tolist(), test.tolist()) for train, test in KFold(n_splits=4).split(np.arange(20))]
    assert mine == reference


def test_kfold_shuffle_is_reproducible():
    a = [(t.tolist(), v.tolist()) for t, v in kfold_indices(50, 5, shuffle=True, seed=3)]
    b = [(t.tolist(), v.tolist()) for t, v in kfold_indices(50, 5, shuffle=True, seed=3)]
    c = [(t.tolist(), v.tolist()) for t, v in kfold_indices(50, 5, shuffle=True, seed=4)]
    assert a == b
    assert a != c


def test_stratified_folds_keep_the_class_balance():
    labels = np.array([0] * 80 + [1] * 20)
    for train, test in stratified_kfold_indices(labels, n_splits=5, seed=0):
        assert abs(labels[test].mean() - 0.2) < 0.06
        assert len(train) + len(test) == 100


def test_stratified_fold_sizes_are_balanced():
    # sklearn's splitter shuffles differently, so compare balance rather than exact sizes
    labels = np.array([0] * 40 + [1] * 20)
    sizes = [len(test) for _, test in stratified_kfold_indices(labels, 4)]
    assert sum(sizes) == 60
    assert max(sizes) - min(sizes) <= 1


def test_leave_one_out():
    folds = list(leave_one_out(4))
    assert len(folds) == 4
    assert [test.tolist() for _, test in folds] == [[0], [1], [2], [3]]
    assert all(len(train) == 3 for train, _ in folds)


def test_validation():
    with pytest.raises(ValueError):
        list(kfold_indices(1))
    with pytest.raises(ValueError):
        list(kfold_indices(10, n_splits=1))
    with pytest.raises(ValueError):
        list(kfold_indices(10, n_splits=11))
    with pytest.raises(ValueError):
        list(stratified_kfold_indices([0, 0, 1, 1], n_splits=3))
    with pytest.raises(ValueError):
        list(leave_one_out(1))
