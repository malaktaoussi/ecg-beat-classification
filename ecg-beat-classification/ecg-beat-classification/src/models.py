"""
Step 5 - Supervised classification.

Five classical classifiers are compared. Hyper-parameters are tuned with a
*patient-wise* cross-validation (GroupKFold on the records of DS1) so that
the validation folds never contain beats of a training patient - otherwise
the tuning would be as optimistic as an intra-patient evaluation.
"""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV

from . import config as C

SVM_MAX_TRAIN = 12000      # RBF-SVM is O(n^2): trained on a stratified subsample


def get_models():
    rs = C.RANDOM_STATE
    return {
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
            {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "SVM (RBF)": (
            make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=rs)),
            {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]}),
        "k-NN": (
            make_pipeline(StandardScaler(), KNeighborsClassifier(weights="distance", n_jobs=2)),
            {"kneighborsclassifier__n_neighbors": [5, 15, 45]}),
        "Random Forest": (
            make_pipeline(StandardScaler(), RandomForestClassifier(
                n_estimators=200, class_weight="balanced_subsample", n_jobs=2, random_state=rs)),
            {"randomforestclassifier__min_samples_leaf": [1, 10, 50]}),
        "Gradient Boosting": (
            make_pipeline(StandardScaler(), HistGradientBoostingClassifier(class_weight="balanced", random_state=rs)),
            {"histgradientboostingclassifier__learning_rate": [0.05, 0.1],
             "histgradientboostingclassifier__max_leaf_nodes": [15, 31]}),
    }


def stratified_subsample(y, groups, n, seed=C.RANDOM_STATE):
    """Subsample keeping the class proportions inside every record."""
    if len(y) <= n:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    frac = n / len(y)
    keep = []
    for g in np.unique(groups):
        for c in (0, 1):
            idx = np.where((groups == g) & (y == c))[0]
            k = int(np.ceil(len(idx) * frac))
            keep.append(rng.choice(idx, min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


def tune(name, X, y, groups, scoring="f1", n_splits=5):
    est, grid = get_models()[name]
    if name.startswith("SVM"):
        s = stratified_subsample(y, groups, SVM_MAX_TRAIN)
        X, y, groups = X[s], y[s], groups[s]
    gs = GridSearchCV(est, grid, scoring=scoring, cv=GroupKFold(n_splits),
                      n_jobs=1, refit=True)
    gs.fit(X, y, groups=groups)
    return gs


def decision_scores(model, X):
    """Continuous score for ROC / PR curves."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)
