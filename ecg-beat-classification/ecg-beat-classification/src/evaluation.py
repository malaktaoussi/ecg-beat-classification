"""
Step 6 - Evaluation metrics.

The positive class is "abnormal" (label 1). Because the data are strongly
imbalanced (~75 % normal beats), accuracy alone is misleading; we report the
metrics recommended by the AAMI EC57 standard (sensitivity Se, positive
predictive value +P) together with specificity, F1, balanced accuracy,
MCC and the threshold-free ROC-AUC / PR-AUC.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, matthews_corrcoef,
                             roc_auc_score, average_precision_score,
                             balanced_accuracy_score, accuracy_score)
from scipy.stats import chi2


def binary_metrics(y_true, y_pred, y_score=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {
        "Acc": accuracy_score(y_true, y_pred),
        "Se (recall)": tp / (tp + fn) if tp + fn else np.nan,
        "Sp": tn / (tn + fp) if tn + fp else np.nan,
        "+P (precision)": tp / (tp + fp) if tp + fp else np.nan,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "BalAcc": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }
    if y_score is not None:
        m["ROC-AUC"] = roc_auc_score(y_true, y_score)
        m["PR-AUC"] = average_precision_score(y_true, y_score)
    return m


def bootstrap_ci(y_true, y_pred, groups, metric=f1_score, n_boot=1000, seed=0):
    """
    95 % confidence interval obtained by resampling *records* (patients) with
    replacement. Beats of the same patient are correlated, so resampling
    individual beats would give intervals that are far too narrow.
    """
    rng = np.random.default_rng(seed)
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    ids = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ids}
    vals = []
    for _ in range(n_boot):
        s = rng.choice(ids, len(ids), replace=True)
        ii = np.concatenate([idx_by[g] for g in s])
        vals.append(metric(y_true[ii], y_pred[ii]))
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(y_true, pred_a, pred_b):
    """McNemar test (with continuity correction) between two classifiers."""
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
    return stat, 1 - chi2.cdf(stat, 1), n01, n10


def recall_per_type(y_pred, symbols) -> pd.Series:
    """Fraction of beats of each annotation type predicted as abnormal."""
    return pd.Series(y_pred).groupby(np.asarray(symbols)).mean()
