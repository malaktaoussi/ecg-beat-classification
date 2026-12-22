"""
Step 4 - Feature selection and dimensionality reduction.

Three families of selection methods are compared:
  * filter   : mutual information, ANOVA F-test
  * embedded : Random-Forest impurity importance, L1-regularised logistic regression
  * (+ a correlation filter to remove redundant features)
and PCA is used as a feature-extraction alternative.
All rankings are computed on the training set (DS1) only.
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score

from . import config as C


def rank_features(X: pd.DataFrame, y, n_mi=15000, seed=C.RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.choice(len(X), min(n_mi, len(X)), replace=False)
    Z = StandardScaler().fit_transform(X)
    mi = mutual_info_classif(Z[s], y[s], random_state=seed)
    F, _ = f_classif(Z, y)
    rf = RandomForestClassifier(200, min_samples_leaf=10, class_weight="balanced_subsample",
                                n_jobs=2, random_state=seed).fit(Z, y)
    l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.05,
                            class_weight="balanced", max_iter=5000).fit(Z, y)
    df = pd.DataFrame({"MI": mi, "ANOVA_F": F, "RF_importance": rf.feature_importances_,
                       "L1_abs_coef": np.abs(l1.coef_[0])}, index=X.columns)
    for c in list(df.columns):
        df[c + "_rank"] = df[c].rank(ascending=False)
    df["mean_rank"] = df[[c for c in df.columns if c.endswith("_rank")]].mean(1)
    return df.sort_values("mean_rank")


def correlation_filter(X: pd.DataFrame, order, thr=0.95) -> list:
    """Greedy removal of features with |rho| > thr, keeping the best-ranked one."""
    corr = X.corr().abs()
    kept = []
    for f in order:
        if all(corr.loc[f, k] <= thr for k in kept):
            kept.append(f)
    return kept


def _clf():
    return make_pipeline(StandardScaler(), HistGradientBoostingClassifier(
        class_weight="balanced", random_state=C.RANDOM_STATE))


def cv_score(X, y, groups, scoring="f1", n_splits=5) -> float:
    return cross_val_score(_clf(), X, y, groups=groups, cv=GroupKFold(n_splits),
                           scoring=scoring, n_jobs=1).mean()


def curve_top_k(X: pd.DataFrame, y, groups, order, ks, scoring="f1"):
    return pd.DataFrame([{"k": k, "score": cv_score(X[order[:k]].to_numpy(), y, groups, scoring)}
                         for k in ks])


def curve_pca(X: pd.DataFrame, y, groups, ns, scoring="f1"):
    rows = []
    for n in ns:
        pipe = make_pipeline(StandardScaler(), PCA(n, random_state=C.RANDOM_STATE),
                             HistGradientBoostingClassifier(class_weight="balanced",
                                                            random_state=C.RANDOM_STATE))
        sc = cross_val_score(pipe, X.to_numpy(), y, groups=groups, cv=GroupKFold(5),
                             scoring=scoring).mean()
        rows.append({"k": n, "score": sc})
    return pd.DataFrame(rows)
