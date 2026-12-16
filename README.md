# kfold-cross-validation

Cross-validation splits from scratch: k-fold, stratified k-fold and leave-one-out, returned as
(train, test) index pairs. The demo runs a real model over the folds and reports the spread, which
is the part people skip.

## Layout

```
cvfold/split.py      kfold_indices, stratified_kfold_indices, leave_one_out
tests/test_split.py  7 tests: coverage, sklearn agreement for k-fold, stratification, validation
demo.py             the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
600 examples, 52.2% positive

5-fold cross-validation
  fold 1: train 480, test 120, accuracy 0.850
  fold 2: train 480, test 120, accuracy 0.900
  fold 3: train 480, test 120, accuracy 0.867
  fold 4: train 480, test 120, accuracy 0.892
  fold 5: train 480, test 120, accuracy 0.825
  mean 0.867, std 0.031, range 0.825 to 0.900

stratified folds on imbalanced data keep the positive rate per fold
  plain folds:      [0.085, 0.11, 0.11, 0.095, 0.1]
  stratified folds: [0.1, 0.1, 0.1, 0.1, 0.1]

leave-one-out on a small sample, where it is affordable
  120 fits in 0.5 s, mean accuracy 0.892
  each fold holds one example, so per-fold scores are 0 or 1 and their std (0.312) says nothing useful
```

`python -m pytest -q`:

```
7 passed in 0.58s
```

## What the numbers say

- Five-fold cross-validation of a logistic regression gives 0.850, 0.900, 0.867, 0.892 and 0.825:
  mean 0.867 with a standard deviation of 0.031. Reporting only the mean would hide a 7.5-point
  spread between the best and worst fold.
- Plain shuffled folds on data with a 10 percent positive rate give positive rates between 0.085 and
  0.110 per fold; stratified folds give exactly 0.100 in all five.
- Leave-one-out on 120 examples takes 0.5 s for 120 fits and reports a mean accuracy of 0.892. Its
  per-fold scores are single examples, so their standard deviation of 0.312 is meaningless as an
  uncertainty estimate.

## Limits

- No grouped splits (same patient or user in train and test), no time-series splits with a gap, no
  nested cross-validation for tuning.
- Shuffling uses numpy's generator; the exact folds will not match sklearn's when shuffling is on.
- Leave-one-out is implemented for completeness, not for use: n fits and a high-variance estimate.
- The demo's model is a fixed logistic regression with hand-set hyperparameters, so the fold spread
  reflects the split, not model selection.
