"""Cross-validation splits and what the fold-to-fold spread tells you."""
import time

import numpy as np

from cvfold import kfold_indices, leave_one_out, stratified_kfold_indices


def make_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    logits = X @ np.array([1.0, -0.8, 0.5, 0.0, 0.3]) + rng.normal(0, 0.5, size=n)
    y = (logits > 0).astype(int)
    return X, y


def train_logreg(X, y, epochs=300, lr=0.5, l2=1e-3):
    X = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
    return w


def accuracy(w, X, y):
    X = np.hstack([X, np.ones((len(X), 1))])
    return float((((1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))) > 0.5).astype(int) == y).mean())


X, y = make_data()
print(f"{len(y)} examples, {y.mean():.1%} positive")
print()
print("5-fold cross-validation")
scores = []
for fold, (train, test) in enumerate(kfold_indices(len(y), n_splits=5, shuffle=True, seed=0), start=1):
    w = train_logreg(X[train], y[train])
    score = accuracy(w, X[test], y[test])
    scores.append(score)
    print(f"  fold {fold}: train {len(train):>3}, test {len(test):>3}, accuracy {score:.3f}")
print(f"  mean {np.mean(scores):.3f}, std {np.std(scores, ddof=1):.3f}, "
      f"range {min(scores):.3f} to {max(scores):.3f}")

print()
print("stratified folds on imbalanced data keep the positive rate per fold")
labels = np.array([0] * 900 + [1] * 100)
np.random.default_rng(1).shuffle(labels)
plain = [labels[test].mean() for _, test in kfold_indices(len(labels), 5, shuffle=True, seed=2)]
stratified = [labels[test].mean() for _, test in stratified_kfold_indices(labels, 5, seed=2)]
print(f"  plain folds:      {[round(float(value), 3) for value in plain]}")
print(f"  stratified folds: {[round(float(value), 3) for value in stratified]}")

print()
print("leave-one-out on a small sample, where it is affordable")
X_small, y_small = make_data(n=120, seed=3)
t0 = time.perf_counter()
loo_scores = [accuracy(train_logreg(X_small[train], y_small[train]), X_small[test], y_small[test])
              for train, test in leave_one_out(len(y_small))]
elapsed = time.perf_counter() - t0
print(f"  {len(loo_scores)} fits in {elapsed:.1f} s, mean accuracy {np.mean(loo_scores):.3f}")
print(f"  each fold holds one example, so per-fold scores are 0 or 1 and their std "
      f"({np.std(loo_scores, ddof=1):.3f}) says nothing useful")
