"""
Step 3 - Unsupervised analysis.

Utilities to (i) choose the number of clusters, (ii) compare a partition with
the expert annotations and (iii) turn clusters into *pseudo-labels*
normal/abnormal that can be used to train a classifier (step 5).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             homogeneity_completeness_v_measure, silhouette_score,
                             davies_bouldin_score, calinski_harabasz_score)


class ClipScaler:
    """
    Winsorisation + standardisation fitted on the training set.

    Distance-based clustering is very sensitive to outliers: without clipping,
    a handful of beats with extreme RR ratios or amplitudes (artefacts) form
    singleton clusters and k-means "wastes" clusters on them. Each feature is
    clipped to its [1 %, 99 %] percentiles of DS1, then standardised.
    """
    def __init__(self, q=0.01):
        self.q = q

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.quantile(X, self.q, 0), np.quantile(X, 1 - self.q, 0)
        Xc = np.clip(X, self.lo_, self.hi_)
        self.mu_, self.sd_ = Xc.mean(0), Xc.std(0) + 1e-12
        return self

    def transform(self, X):
        return (np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_) - self.mu_) / self.sd_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def purity(y_true, clusters) -> float:
    ct = pd.crosstab(clusters, y_true)
    return ct.max(axis=1).sum() / ct.values.sum()


def compare_with_annotations(y_true, clusters) -> dict:
    h, c, v = homogeneity_completeness_v_measure(y_true, clusters)
    return {"ARI": adjusted_rand_score(y_true, clusters),
            "NMI": normalized_mutual_info_score(y_true, clusters),
            "Homogeneity": h, "Completeness": c, "V-measure": v,
            "Purity": purity(y_true, clusters)}


def internal_indices(Z, ks, n_sample=8000, seed=0) -> pd.DataFrame:
    """Elbow (inertia), silhouette, Davies-Bouldin and Calinski-Harabasz for each k."""
    rng = np.random.default_rng(seed)
    s = rng.choice(len(Z), min(n_sample, len(Z)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=5, random_state=seed).fit(Z)
        lab = km.labels_
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Z[s], lab[s]),
                     "davies_bouldin": davies_bouldin_score(Z[s], lab[s]),
                     "calinski_harabasz": calinski_harabasz_score(Z[s], lab[s])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# from clusters to normal / abnormal labels
# --------------------------------------------------------------------------
def minority_is_abnormal(clusters) -> np.ndarray:
    """Zero-label rule: the largest cluster is 'normal', every other cluster is 'abnormal'.
    Justified by the prior knowledge that most beats of a Holter recording are normal."""
    big = np.bincount(clusters).argmax()
    return (clusters != big).astype(int)


def cluster_then_label(clusters, y_expert, m=3, seed=0):
    """
    Weakly-supervised rule: a cardiologist annotates only `m` randomly chosen
    beats in each cluster; the majority label is propagated to the whole cluster.
    Returns the pseudo-labels and the number of expert labels actually used.
    """
    rng = np.random.default_rng(seed)
    y_pseudo = np.zeros(len(clusters), dtype=int)
    used = 0
    for k in np.unique(clusters):
        idx = np.where(clusters == k)[0]
        s = rng.choice(idx, min(m, len(idx)), replace=False)
        used += len(s)
        y_pseudo[idx] = int(y_expert[s].mean() > 0.5)
    return y_pseudo, used


def oracle_majority(clusters, y_expert) -> np.ndarray:
    """Each cluster gets the majority label of ALL its beats (upper bound, analysis only)."""
    maj = pd.Series(y_expert).groupby(clusters).mean()
    return (maj.reindex(clusters).to_numpy() > 0.5).astype(int)
