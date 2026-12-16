"""Cross-validation splits: k-fold, stratified k-fold and leave-one-out.

Splits are returned as (train_index, test_index) pairs of numpy arrays, which is the shape every
scorer wants and the shape sklearn's splitters produce.
"""
from __future__ import annotations

import numpy as np


def kfold_indices(n_samples: int, n_splits: int = 5, shuffle: bool = False, seed: int = 0):
    if n_samples < 2:
        raise ValueError("need at least two samples")
    if not 2 <= n_splits <= n_samples:
        raise ValueError("n_splits must be between 2 and n_samples")
    indices = np.arange(n_samples)
    if shuffle:
        indices = np.random.default_rng(seed).permutation(indices)
    folds = np.array_split(indices, n_splits)
    for i, test in enumerate(folds):
        train = np.concatenate([fold for j, fold in enumerate(folds) if j != i])
        yield np.sort(train), np.sort(test)


def stratified_kfold_indices(labels, n_splits: int = 5, seed: int = 0):
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if not 2 <= n_splits <= len(labels):
        raise ValueError("n_splits must be between 2 and n_samples")
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(labels), dtype=int)
    for value in np.unique(labels):
        members = np.flatnonzero(labels == value)
        members = rng.permutation(members)
        assignment[members] = np.arange(len(members)) % n_splits
    for fold in range(n_splits):
        test = np.flatnonzero(assignment == fold)
        train = np.flatnonzero(assignment != fold)
        if len(test) == 0:
            raise ValueError("a fold came out empty, use fewer splits")
        yield np.sort(train), np.sort(test)


def leave_one_out(n_samples: int):
    if n_samples < 2:
        raise ValueError("need at least two samples")
    for i in range(n_samples):
        train = np.array([j for j in range(n_samples) if j != i])
        yield train, np.array([i])
