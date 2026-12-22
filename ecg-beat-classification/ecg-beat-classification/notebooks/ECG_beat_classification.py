# %% [markdown]
# # Project II — ECG Beat Classification (MIT-BIH Arrhythmia Database)
#
# **Objective.** Build a machine-learning pipeline that classifies individual heartbeats as
# **normal** or **abnormal**, first by exploring the structure of the beats without labels
# (clustering), then with supervised classifiers trained either on the **expert annotations**
# or on **labels obtained from clustering**.
#
# Notebook outline (follows the six points of the assignment):
#
# 1. Data loading & preprocessing
# 2. Feature extraction & representation
# 3. Unsupervised analysis
# 4. Feature selection & dimensionality reduction
# 5. Supervised classification (expert labels vs cluster labels)
# 6. Evaluation & comparison
#
# All reusable code is in the `src/` package; this notebook runs the experiments and comments
# the results. Every figure is saved in `results/figures/` and every table in `results/tables/`.

# %%
import os, sys, time, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import config as C
from src.data_loading import download_mitdb, load_record, record_info
from src.preprocessing import remove_baseline, lowpass, build_dataset
from src.features import extract_all, family_columns, FAMILIES, HANDCRAFTED
from src import clustering as CL
from src import selection as SEL
from src import models as M
from src import evaluation as EV
from src.plotting import set_style, save, PALETTE, NORMAL_C, ABNORMAL_C, INK2

set_style()
GRID_C = "#c9c8c2"
pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)
T0 = time.time()
rng = np.random.default_rng(C.RANDOM_STATE)

def savetab(df, name):
    df.to_csv(C.TAB_DIR / f"{name}.csv")
    return df

# %% [markdown]
# ## 1. Data and preprocessing
#
# ### 1.1 The MIT-BIH Arrhythmia Database
# 48 half-hour two-lead ambulatory recordings (47 subjects), sampled at 360 Hz with 11-bit
# resolution over a 10 mV range. Each beat was annotated independently by two or more
# cardiologists. We use the **MLII** lead, which is available in 46/48 records (record 114
# has its leads swapped, handled by selecting the lead by name).
#
# **Protocol choices**
# * The four **paced** records (102, 104, 107, 217) are removed, as recommended by AAMI EC57.
# * **Inter-patient split** of de Chazal et al. (2004): DS1 (22 records) for training and model
#   selection, DS2 (22 other records) for the final test. A patient never appears in both sets,
#   which is the realistic setting (the model must work on a *new* patient).
# * **Binary label**: *normal* = beats annotated `N`; *abnormal* = every other beat type
#   (bundle branch blocks L/R, atrial/nodal premature beats A/a/J/S, escape beats e/j,
#   ventricular beats V/E, fusion F). Unclassifiable beats `Q` are discarded.

# %%
download_mitdb()          # no-op if the files are already there
info = pd.DataFrame([record_info(r) for r in C.ALL_RECORDS]).set_index("record")
info["set"] = ["DS1" if r in C.DS1 else "DS2" if r in C.DS2 else "excluded (paced)" for r in info.index]
info.head(8)

# %% [markdown]
# ### 1.2 Preprocessing
# * **Baseline wander** (respiration, electrode movement, < 0.5 Hz) is removed with two cascaded
#   median filters of 200 ms and 600 ms: the first removes the QRS and P waves, the second the
#   T wave; what remains is the baseline, which is subtracted.
# * **High-frequency noise** (muscle artefacts, 60 Hz power-line) is removed with a 4th-order
#   Butterworth low-pass filter at 40 Hz applied forward and backward (`filtfilt`, zero phase,
#   so the timing of the waves is not shifted).
# * **Segmentation**: each beat is a window of 252 samples (−250 ms / +450 ms) around the R peak
#   given by the annotation file. Using the reference R positions isolates the classification
#   problem from QRS detection (a Pan–Tompkins detector would be needed in a real device).

# %%
raw, ann_s, ann_sym = load_record(208)
fs = C.FS
a, b = 60 * fs, 70 * fs
base = raw - remove_baseline(raw)
filt = lowpass(remove_baseline(raw))
t = np.arange(a, b) / fs

fig, ax = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
ax[0].plot(t, raw[a:b], color=INK2, lw=1, label="raw MLII")
ax[0].plot(t, base[a:b], color=ABNORMAL_C, lw=2, label="estimated baseline (median filters)")
ax[0].set_ylabel("mV"); ax[0].legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.08))
ax[0].set_title("Record 208 — raw signal and baseline estimate", pad=26)
ax[1].plot(t, filt[a:b], color=NORMAL_C, lw=1.2)
sel = (ann_s >= a) & (ann_s < b) & np.isin(ann_sym, C.BEAT_SYMBOLS)
for s_, sy in zip(ann_s[sel], ann_sym[sel]):
    ax[1].annotate(sy, (s_ / fs, filt[s_] + 0.15), ha="center", fontsize=8,
                   color=ABNORMAL_C if sy != "N" else INK2)
ax[1].set_title("After baseline removal and 40 Hz low-pass filtering (with beat annotations)")
ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("mV")
save(fig, "fig01_preprocessing")

# %%
t0 = time.time()
beats1, meta1 = build_dataset(C.DS1, cache_name="DS1")
beats2, meta2 = build_dataset(C.DS2, cache_name="DS2")
print(f"DS1: {beats1.shape}, DS2: {beats2.shape}  ({time.time()-t0:.0f}s)")

counts = pd.concat({
    "DS1 (train)": meta1.symbol.value_counts(), "DS2 (test)": meta2.symbol.value_counts()}, axis=1).fillna(0).astype(int)
counts["AAMI class"] = [C.AAMI_MAP[s] for s in counts.index]
counts["binary label"] = np.where(counts.index == "N", "normal", "abnormal")
counts = counts.sort_values("DS1 (train)", ascending=False)
counts.loc["Total"] = [counts["DS1 (train)"].sum(), counts["DS2 (test)"].sum(), "", ""]
savetab(counts, "tab01_beat_counts")
counts

# %%
print("Proportion of abnormal beats: DS1 = %.1f %%, DS2 = %.1f %%" % (100 * meta1.label.mean(), 100 * meta2.label.mean()))
per_rec = pd.concat([meta1, meta2]).groupby("record").agg(
    n_beats=("label", "size"), abnormal_pct=("label", lambda s: 100 * s.mean()),
    main_types=("symbol", lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts().head(3).items())))
per_rec["set"] = ["DS1" if r in C.DS1 else "DS2" for r in per_rec.index]
savetab(per_rec, "tab02_per_record")

fig, ax = plt.subplots(figsize=(11, 3.2))
order = per_rec.sort_values(["set", "abnormal_pct"]).index
ax.bar(range(len(order)), per_rec.loc[order, "abnormal_pct"],
       color=[NORMAL_C if per_rec.loc[r, "set"] == "DS1" else ABNORMAL_C for r in order], width=0.75)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=8)
ax.set_ylabel("% abnormal beats"); ax.set_title("Proportion of abnormal beats per record (blue = DS1 train, orange = DS2 test)")
save(fig, "fig02_abnormal_per_record")

# %% [markdown]
# The proportion of abnormal beats is extremely heterogeneous between patients: some records
# are almost 100 % abnormal (bundle-branch blocks: 109, 111, 118, 124, 207, 212, 214, 231),
# others contain almost only normal beats. This **inter-patient variability** is the main
# difficulty of the problem.

# %%
types = ["N", "L", "R", "A", "V", "F"]
names = {"N": "Normal", "L": "Left BBB", "R": "Right BBB", "A": "Atrial premature",
         "V": "Premature ventricular", "F": "Fusion"}
tt = (np.arange(C.BEAT_LEN) - C.PRE_R) / fs * 1000
fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharex=True, sharey=True)
for ax, sy in zip(axes.ravel(), types):
    B = beats1[meta1.symbol.values == sy]
    sub = B[rng.choice(len(B), min(40, len(B)), replace=False)]
    ax.plot(tt, sub.T, color=GRID_C, lw=0.5, alpha=0.6)
    ax.plot(tt, np.median(B, 0), color=NORMAL_C if sy == "N" else ABNORMAL_C, lw=2.2)
    ax.set_title(f"{sy} — {names[sy]} (n={len(B)})", fontsize=10)
    ax.axvline(0, color=INK2, lw=0.6, ls=":")
for ax in axes[1]: ax.set_xlabel("time from R peak (ms)")
for ax in axes[:, 0]: ax.set_ylabel("mV")
fig.suptitle("Segmented beats of DS1: 40 random examples (grey) and median beat (colour)", y=1.0)
fig.tight_layout()
save(fig, "fig03_beat_types")

# %% [markdown]
# ## 2. Feature extraction and representation
#
# Each beat is described by 138 features grouped in five families:
#
# | Family | # | Content |
# |---|---|---|
# | Temporal (RR) | 9 | pre-RR, post-RR, local mean RR (10 beats), 5-min mean RR, RR normalised by the patient mean, post/pre ratio (compensatory pause) |
# | Morphological | 20 | R, Q, S amplitudes, QRS width (derivative threshold), QRS energy/area, max slopes, P- and T-wave amplitude, T position, correlation and distance with the record's median beat |
# | Statistical | 14 | mean, std, skewness, kurtosis, min, max, peak-to-peak, MAD, energy, QRS std/skew/kurtosis, zero crossings, spectral entropy |
# | Wavelet | 32 | db4 DWT on 4 levels: relative energy and std of each sub-band + the 22 A4 approximation coefficients |
# | Raw waveform | 63 | beat down-sampled to 90 Hz (no hand-crafting) |
#
# The normalised RR features and the similarity to the record template are **computed without
# labels** (as a Holter device would do), and they make the features less patient-dependent.

# %%
t0 = time.time()
F1 = extract_all(beats1, meta1)
F2 = extract_all(beats2, meta2)
if os.environ.get("QUICK"):          # smoke-test mode: 1 beat out of 10
    k1, k2 = np.arange(0, len(F1), 10), np.arange(0, len(F2), 10)
    beats1, meta1, F1 = beats1[k1], meta1.iloc[k1].reset_index(drop=True), F1.iloc[k1].reset_index(drop=True)
    beats2, meta2, F2 = beats2[k2], meta2.iloc[k2].reset_index(drop=True), F2.iloc[k2].reset_index(drop=True)
y1, y2 = meta1.label.to_numpy(), meta2.label.to_numpy()
g1, g2 = meta1.record.to_numpy(), meta2.record.to_numpy()
print(f"Features: {F1.shape[1]}  ({time.time()-t0:.0f}s)")
fam_table = pd.DataFrame({fam: [len(family_columns(F1, p))] for fam, p in FAMILIES.items()}, index=["# features"]).T
fam_table

# %%
key = ["rr_pre_norm", "rr_ratio", "mor_qrs_width", "mor_template_corr", "mor_qrs_abs_area", "wt_relE_D2"]
lab = {"rr_pre_norm": "pre-RR / mean RR", "rr_ratio": "post-RR / pre-RR", "mor_qrs_width": "QRS width (ms)",
       "mor_template_corr": "corr. with record template", "mor_qrs_abs_area": "QRS |area| (mV·s)",
       "wt_relE_D2": "rel. energy D2 (45–90 Hz)"}
d = F1[key].copy(); d["type"] = meta1.symbol.where(meta1.symbol.isin(types), "other")
fig, axes = plt.subplots(2, 3, figsize=(11, 5.4))
for ax, f in zip(axes.ravel(), key):
    lo, hi = d[f].quantile([0.01, 0.99])
    sns.boxplot(data=d, x="type", y=f, order=types, ax=ax, showfliers=False, width=0.6,
                palette=[NORMAL_C] + [ABNORMAL_C] * 5, linewidth=0.9)
    ax.set_ylim(lo, hi); ax.set_title(lab[f]); ax.set_xlabel(""); ax.set_ylabel("")
fig.suptitle("Distribution of some features per beat type (DS1)", y=1.0); fig.tight_layout()
save(fig, "fig04_feature_boxplots")

# %% [markdown]
# ### 2.1 Comparison of the representations
# To compare the representations we train the same two classifiers (logistic regression,
# gradient boosting) on each family. Two numbers are reported: the **patient-wise 5-fold
# cross-validation** F1 on DS1 (GroupKFold on records — used for decisions) and the F1 on the
# held-out patients of DS2 (only reported, never used to choose anything).

# %%
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

reps = dict(FAMILIES)
reps["Temporal + Morphological"] = ["rr_", "mor_"]
reps["All hand-crafted (RR+mor+stat+wav)"] = HANDCRAFTED
reps["All features"] = HANDCRAFTED + ["raw_"]
clfs = {"LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
        "GradBoost": lambda: make_pipeline(StandardScaler(), HistGradientBoostingClassifier(class_weight="balanced", random_state=0))}
rows = []
t0 = time.time()
for rname, pref in reps.items():
    cols = family_columns(F1, pref)
    for cname, mk in clfs.items():
        cv = cross_val_score(mk(), F1[cols].to_numpy(), y1, groups=g1, cv=GroupKFold(5), scoring="f1").mean()
        test = f1_score(y2, mk().fit(F1[cols].to_numpy(), y1).predict(F2[cols].to_numpy()))
        rows.append({"representation": rname, "n_features": len(cols), "classifier": cname, "CV F1 (DS1)": cv, "Test F1 (DS2)": test})
rep_res = pd.DataFrame(rows)
savetab(rep_res, "tab03_representations")
print(f"{time.time()-t0:.0f}s")
rep_res.pivot(index="representation", columns="classifier", values=["CV F1 (DS1)", "Test F1 (DS2)"]).round(3)

# %%
pv = rep_res.pivot(index="representation", columns="classifier", values="CV F1 (DS1)").loc[list(reps)]
fig, ax = plt.subplots(figsize=(9, 3.6))
y_ = np.arange(len(pv))
ax.barh(y_ - 0.18, pv["LogReg"], 0.34, color=PALETTE[0], label="Logistic regression")
ax.barh(y_ + 0.18, pv["GradBoost"], 0.34, color=PALETTE[1], label="Gradient boosting")
ax.set_yticks(y_); ax.set_yticklabels(pv.index); ax.invert_yaxis()
ax.set_xlabel("patient-wise CV F1 (DS1)"); ax.legend(loc="lower right")
ax.set_title("Which representation separates normal from abnormal beats?")
save(fig, "fig05_representations")

# %% [markdown]
# ## 3. Unsupervised analysis
#
# Question: *do the beats form natural groups, and do these groups correspond to the
# annotations?* No label is used to build the clusters; labels are only used afterwards to
# evaluate them with external indices (ARI, NMI, homogeneity, completeness, purity).
#
# **Representation for clustering.** The *temporal + morphological* features (29 features),
# standardised. They are chosen a priori from domain knowledge (rhythm + shape of the QRS,
# which is how a cardiologist reads a beat) so that the clustering stays completely label-free.
# We also check below what happens with the other representations.
#
# **Outliers.** A first run with a plain `StandardScaler` gave degenerate partitions: k-means
# with k = 8 produced two clusters containing a single beat each (artefacts with extreme RR
# ratios), and k = 2 isolated a handful of outliers from everything else. Every feature is
# therefore **winsorised** at its 1st and 99th percentiles (computed on DS1) before
# standardisation (`ClipScaler` in `src/clustering.py`).

# %%
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE

clu_cols = family_columns(F1, ["rr_", "mor_"])
sc_clu = CL.ClipScaler(0.01).fit(F1[clu_cols])   # winsorisation [1%, 99%] + standardisation
Zc1 = sc_clu.transform(F1[clu_cols])
Zc2 = sc_clu.transform(F2[clu_cols])

t0 = time.time()
ks = list(range(2, 13))
idx_df = CL.internal_indices(Zc1, ks)
savetab(idx_df, "tab04_internal_indices")
print(f"{time.time()-t0:.0f}s")
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
axes[0].plot(idx_df.k, idx_df.inertia, "o-"); axes[0].set_title("Elbow: inertia (within-cluster SS)")
axes[1].plot(idx_df.k, idx_df.silhouette, "o-", color=PALETTE[1]); axes[1].set_title("Silhouette (higher = better)")
axes[2].plot(idx_df.k, idx_df.davies_bouldin, "o-", color=PALETTE[2]); axes[2].set_title("Davies–Bouldin (lower = better)")
for ax in axes: ax.set_xlabel("number of clusters k")
fig.tight_layout(); save(fig, "fig06_choice_of_k")
idx_df.round(3)

# %%
k_sil = int(idx_df.loc[idx_df.silhouette.idxmax(), "k"])
print("k maximising the silhouette:", k_sil)

# Algorithms are compared on a random subsample of 10 000 DS1 beats
# (hierarchical clustering is O(n^2) in memory).
sub = rng.choice(len(Zc1), min(10000, len(Zc1)), replace=False)
Zs, ys, syms, recs = Zc1[sub], y1[sub], meta1.symbol.values[sub], g1[sub]
aami_s = meta1.aami.values[sub]

# DBSCAN: eps chosen at the knee of the sorted 20-NN distance curve
nn = NearestNeighbors(n_neighbors=20).fit(Zs)
kd = np.sort(nn.kneighbors(Zs)[0][:, -1])
eps = float(np.quantile(kd, 0.90))

algos = {
    "K-means (k=2)": KMeans(2, n_init=10, random_state=0),
    **({f"K-means (k={k_sil}, best silhouette)": KMeans(k_sil, n_init=10, random_state=0)} if k_sil not in (2, 8) else {}),
    "K-means (k=8)": KMeans(8, n_init=10, random_state=0),
    "GMM (k=8, full cov.)": GaussianMixture(8, covariance_type="full", random_state=0),
    "Hierarchical Ward (k=2)": AgglomerativeClustering(2, linkage="ward"),
    "Hierarchical Ward (k=8)": AgglomerativeClustering(8, linkage="ward"),
    "Hierarchical average (k=8)": AgglomerativeClustering(8, linkage="average"),
    f"DBSCAN (eps={eps:.2f}, minPts=20)": DBSCAN(eps=eps, min_samples=20),
}
rows, parts = [], {}
for name, alg in algos.items():
    c = alg.fit_predict(Zs)
    parts[name] = c
    r = {"algorithm": name, "n_clusters": len(set(c) - {-1})}
    r.update({f"{k} (binary)": v for k, v in CL.compare_with_annotations(ys, c).items() if k in ("ARI", "NMI", "Purity")})
    r["NMI (AAMI 4 classes)"] = CL.compare_with_annotations(aami_s, c)["NMI"]
    r["NMI (beat type)"] = CL.compare_with_annotations(syms, c)["NMI"]
    r["NMI (patient id)"] = CL.compare_with_annotations(recs, c)["NMI"]
    rows.append(r)
clu_res = pd.DataFrame(rows).set_index("algorithm")
savetab(clu_res, "tab05_clustering_algorithms")
print("DBSCAN noise points:", np.mean(parts[list(algos)[-1]] == -1).round(3),
      "| abnormal among noise:", ys[parts[list(algos)[-1]] == -1].mean().round(3),
      "| abnormal among core/border:", ys[parts[list(algos)[-1]] != -1].mean().round(3))
clu_res.round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(kd, color=PALETTE[0]); ax[0].axhline(eps, color=PALETTE[1], ls="--", lw=1)
ax[0].set_title("DBSCAN: sorted distance to the 20th neighbour"); ax[0].set_xlabel("points (sorted)"); ax[0].set_ylabel("distance")
from scipy.cluster.hierarchy import linkage, dendrogram
ss = rng.choice(len(Zs), min(2000, len(Zs)), replace=False)
Lk = linkage(Zs[ss], "ward")
dendrogram(Lk, truncate_mode="lastp", p=25, ax=ax[1], color_threshold=None, above_threshold_color=PALETTE[0], no_labels=True)
ax[1].set_title("Ward dendrogram (2 000 beats, last 25 merges)"); ax[1].set_ylabel("merge distance")
fig.tight_layout(); save(fig, "fig07_dbscan_dendrogram")

# %% [markdown]
# ### 3.1 What do the clusters contain?
# Contingency table between the k-means clusters (k = 8, full DS1) and the beat types,
# normalised per cluster.

# %%
km8 = KMeans(8, n_init=10, random_state=0).fit(Zc1)
ct = pd.crosstab(km8.labels_, meta1.symbol, normalize="index")[["N", "L", "R", "A", "a", "J", "V", "E", "F"]]
ct.index = [f"C{i} (n={n})" for i, n in enumerate(np.bincount(km8.labels_))]
ct_rec = pd.crosstab(km8.labels_, meta1.record, normalize="index")
ct["top record (share)"] = [f"{c} ({v:.0%})" for c, v in zip(ct_rec.idxmax(1), ct_rec.max(1))]
savetab(ct, "tab06_kmeans8_contingency")
fig, ax = plt.subplots(figsize=(8, 3.8))
sns.heatmap(ct.drop(columns="top record (share)").astype(float), annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax, annot_kws={"fontsize": 8})
ax.set_xlabel("expert beat annotation"); ax.set_ylabel("k-means cluster")
ax.set_title("Composition of the 8 k-means clusters (row-normalised)")
save(fig, "fig08_contingency")
ct

# %%
sub2 = rng.choice(len(Zc1), min(4000, len(Zc1)), replace=False)
P2 = PCA(2, random_state=0).fit(Zc1)
E_pca = P2.transform(Zc1[sub2])
E_tsne = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(Zc1[sub2])
km2 = KMeans(2, n_init=10, random_state=0).fit(Zc1)
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for row, (E, nm) in enumerate([(E_pca, "PCA"), (E_tsne, "t-SNE")]):
    for col, (lab_, title) in enumerate([(y1[sub2], "expert label"), (km8.labels_[sub2], "k-means cluster (k=8)")]):
        ax = axes[row, col]
        if col == 0:
            for v, cc, ln in [(0, NORMAL_C, "normal"), (1, ABNORMAL_C, "abnormal")]:
                m_ = lab_ == v; ax.scatter(E[m_, 0], E[m_, 1], s=4, c=cc, label=ln, alpha=0.6, linewidths=0)
            ax.legend(markerscale=3, loc="best")
        else:
            cm8 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
            for k in range(8):
                m_ = lab_ == k; ax.scatter(E[m_, 0], E[m_, 1], s=4, c=cm8[k], label=f"C{k}", alpha=0.6, linewidths=0)
            ax.legend(markerscale=3, ncol=4, fontsize=7, loc="best")
        ax.set_title(f"{nm} — coloured by {title}"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); save(fig, "fig09_embeddings")
print("PCA(2) explained variance: %.1f %%" % (100 * P2.explained_variance_ratio_.sum()))

# %% [markdown]
# ### 3.2 Effect of the representation and of the number of clusters on the agreement with the annotations
# For every k we also compute the **best achievable binary accuracy** of the partition
# (each cluster labelled with its majority class = cluster *purity* for the binary task) and
# the NMI with the patient identity, to see if the clusters capture the beat type or the patient.

# %%
rows = []
t0 = time.time()
for rname, pref in [("Temporal + Morphological", ["rr_", "mor_"]), ("All hand-crafted", HANDCRAFTED), ("Raw waveform", ["raw_"])]:
    cols = family_columns(F1, pref)
    Z = CL.ClipScaler(0.01).fit_transform(F1[cols])
    if Z.shape[1] > 30:
        Z = PCA(0.95, random_state=0).fit_transform(Z)
    for k in [2, 4, 8, 16, 32, 64, 128]:
        c = KMeans(k, n_init=3, random_state=0).fit_predict(Z)
        rows.append({"representation": rname, "k": k,
                     "ARI (binary)": CL.compare_with_annotations(y1, c)["ARI"],
                     "purity (binary)": CL.purity(y1, c),
                     "NMI (beat type)": CL.compare_with_annotations(meta1.symbol.values, c)["NMI"],
                     "NMI (patient)": CL.compare_with_annotations(g1, c)["NMI"]})
kk = pd.DataFrame(rows)
savetab(kk, "tab07_k_vs_agreement")
print(f"{time.time()-t0:.0f}s")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
for i, (rname, gdf) in enumerate(kk.groupby("representation", sort=False)):
    axes[0].plot(gdf.k, gdf["purity (binary)"], "o-", color=PALETTE[i], label=rname)
    axes[1].plot(gdf.k, gdf["NMI (beat type)"], "o-", color=PALETTE[i], label=rname)
    axes[2].plot(gdf.k, gdf["NMI (patient)"], "o-", color=PALETTE[i], label=rname)
axes[0].axhline(1 - y1.mean(), color=INK2, ls=":", lw=1); axes[0].text(2, 1 - y1.mean() + 0.005, "majority class", fontsize=8, color=INK2)
for ax, ttl in zip(axes, ["purity w.r.t. normal/abnormal", "NMI with beat type", "NMI with patient (record)"]):
    ax.set_xscale("log", base=2); ax.set_xlabel("k"); ax.set_title(ttl)
axes[0].legend(fontsize=8)
fig.tight_layout(); save(fig, "fig10_k_vs_agreement")
kk.pivot(index="k", columns="representation", values=["purity (binary)", "NMI (patient)"]).round(3)

# %% [markdown]
# ## 4. Feature selection and dimensionality reduction
#
# All rankings are computed on DS1 only. Four criteria are combined:
# mutual information and ANOVA F (filters), Random-Forest importance and the absolute
# coefficients of an L1-penalised logistic regression (embedded methods). The final ranking
# is the mean rank over the four criteria, followed by a correlation filter (|ρ| > 0.95).
# The number of features is chosen with the patient-wise cross-validation on DS1.

# %%
t0 = time.time()
ranking = SEL.rank_features(F1, y1)
savetab(ranking, "tab08_feature_ranking")
print(f"{time.time()-t0:.0f}s")
ranking[["MI", "ANOVA_F", "RF_importance", "L1_abs_coef", "mean_rank"]].head(20)

# %%
from scipy.stats import spearmanr
crit = ["MI", "ANOVA_F", "RF_importance", "L1_abs_coef"]
rho = pd.DataFrame([[spearmanr(ranking[a], ranking[b])[0] for b in crit] for a in crit], index=crit, columns=crit)
top20 = {c: set(ranking[c].sort_values(ascending=False).index[:20]) for c in crit}
print("Features in the top-20 of all four criteria:", sorted(set.intersection(*top20.values())))
rho.round(2)

# %%
order_mean = SEL.correlation_filter(F1, list(ranking.index), thr=0.95)
print(f"{len(order_mean)} features left after the correlation filter (from {F1.shape[1]})")
order_mi = list(ranking.sort_values("MI", ascending=False).index)
order_rf = list(ranking.sort_values("RF_importance", ascending=False).index)
order_l1 = list(ranking.sort_values("L1_abs_coef", ascending=False).index)

t0 = time.time()
ks_sel = [3, 5, 10, 15, 20, 30, 50, 80]
# to keep the running time reasonable the curves are computed on 40 % of the DS1 beats
# (random subsample stratified by record and class; all 22 records are kept)
ssel = M.stratified_subsample(y1, g1, int(0.4 * len(y1)))
F1s, y1s, g1s = F1.iloc[ssel], y1[ssel], g1[ssel]
curves = {}
for nm, order in [("mean rank + corr. filter", order_mean), ("mutual information", order_mi),
                  ("RF importance", order_rf), ("L1 logistic", order_l1)]:
    kv = [k for k in ks_sel if k <= len(order)]
    curves[nm] = SEL.curve_top_k(F1s, y1s, g1s, order, kv)
pca_curve = SEL.curve_pca(F1s, y1s, g1s, [2, 5, 10, 20, 40])
all_score = SEL.cv_score(F1s.to_numpy(), y1s, g1s)
print(f"{time.time()-t0:.0f}s ; all {F1.shape[1]} features: CV F1 = {all_score:.3f}")
sel_df = pd.concat({**curves, "PCA (components)": pca_curve}).reset_index(level=0).rename(columns={"level_0": "method"})
savetab(sel_df, "tab09_selection_curves")

# %%
pca_full = PCA(random_state=0).fit(StandardScaler().fit_transform(F1))
cum = np.cumsum(pca_full.explained_variance_ratio_)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for i, (nm, cdf) in enumerate(curves.items()):
    ax[0].plot(cdf.k, cdf.score, "o-", color=PALETTE[i], label=nm, ms=4)
ax[0].plot(pca_curve.k, pca_curve.score, "s--", color=PALETTE[4], label="PCA components", ms=4)
ax[0].axhline(all_score, color=INK2, ls=":", lw=1); ax[0].text(50, all_score + 0.004, f"all {F1.shape[1]} features", fontsize=8, color=INK2)
ax[0].set_xscale("log"); ax[0].set_xticks([2, 3, 5, 10, 20, 30, 50, 80]); ax[0].set_xticklabels([2, 3, 5, 10, 20, 30, 50, 80]); ax[0].minorticks_off()
ax[0].set_xlabel("number of features / components"); ax[0].set_ylabel("patient-wise CV F1 (DS1)")
ax[0].set_title("Performance vs. size of the feature set"); ax[0].legend(fontsize=8)
ax[1].plot(np.arange(1, len(cum) + 1), cum, color=PALETTE[0])
for thr in (0.90, 0.95, 0.99):
    n_ = int(np.searchsorted(cum, thr) + 1); ax[1].axhline(thr, color=GRID_C, lw=0.8)
    ax[1].annotate(f"{thr:.0%}: {n_} comp.", (n_, thr), xytext=(n_ + 8, thr - 0.07), fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax[1].set_xlabel("number of principal components"); ax[1].set_ylabel("cumulative explained variance"); ax[1].set_title("PCA on the 138 standardised features")
fig.tight_layout(); save(fig, "fig11_feature_selection")

# %%
best_curve = curves["mean rank + corr. filter"]
best_k = int(best_curve.loc[best_curve.score.idxmax(), "k"])
# parsimony: smallest k whose score is within 0.01 of the best one
k_star = int(best_curve.loc[best_curve.score >= best_curve.score.max() - 0.01, "k"].min())
S_star = order_mean[:k_star]
print(f"best k = {best_k} (CV F1 = {best_curve.score.max():.3f}); retained k* = {k_star} (parsimony rule)")
print("Selected features S*:", S_star)
pd.Series(S_star).to_csv(C.TAB_DIR / "selected_features.csv", index=False)

top = F1[S_star].corr()
fig, ax = plt.subplots(figsize=(0.32 * k_star + 3, 0.3 * k_star + 2.5))
sns.heatmap(top, cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": 0.6}, xticklabels=True, yticklabels=True)
ax.tick_params(labelsize=7); ax.set_title("Correlation between the selected features")
save(fig, "fig12_selected_corr")

# %% [markdown]
# ## 5. Supervised classification
#
# ### 5.1 Training with the expert annotations
# Five classifiers, hyper-parameters tuned by **GroupKFold (5 folds, grouped by record) on DS1**,
# optimising the F1-score of the abnormal class. `class_weight="balanced"` compensates the
# imbalance (≈ 25 % abnormal). The RBF-SVM is trained on a stratified subsample of 12 000 beats
# (quadratic complexity). The selected models are then refitted on the whole DS1 and evaluated
# **once** on DS2.

# %%
X1, X2 = F1[S_star].to_numpy(), F2[S_star].to_numpy()
tuned, rows = {}, []
t0 = time.time()
for name in M.get_models():
    t1 = time.time()
    gs = M.tune(name, X1, y1, g1)
    tuned[name] = gs
    rows.append({"model": name, "best params": {k.split("__")[1]: v for k, v in gs.best_params_.items()},
                 "CV F1 (DS1)": gs.best_score_, "fit time (s)": time.time() - t1})
    print(f"{name:20s} CV F1={gs.best_score_:.3f}  {gs.best_params_}  ({time.time()-t1:.0f}s)")
tune_df = pd.DataFrame(rows).set_index("model")
savetab(tune_df, "tab10_tuning")
print(f"total {time.time()-t0:.0f}s")

# %%
rows, preds_exp, scores_exp = [], {}, {}
for name, gs in tuned.items():
    model = gs.best_estimator_
    p = model.predict(X2); s = M.decision_scores(model, X2)
    preds_exp[name], scores_exp[name] = p, s
    rows.append({"model": name, **EV.binary_metrics(y2, p, s)})
res_exp = pd.DataFrame(rows).set_index("model")
savetab(res_exp, "tab11_test_expert_labels")
res_exp.round(3)

# %%
best_name = res_exp["F1"].idxmax()   # reported only; the choice by CV is shown in tab10
cv_best = tune_df["CV F1 (DS1)"].idxmax()
print("Best model on CV (DS1):", cv_best, "| best on test (DS2):", best_name)
MAIN = cv_best      # the model chosen on the validation data is the one we keep

# %% [markdown]
# ### 5.2 Intra-patient vs inter-patient evaluation
# Many papers report > 98 % accuracy on MIT-BIH with a *random* split of the beats. In that
# setting beats of the same patient are in both training and test sets. We reproduce this
# protocol to measure how optimistic it is.

# %%
from sklearn.model_selection import train_test_split
Xall = np.vstack([X1, X2]); yall = np.r_[y1, y2]
Xa, Xb, ya, yb = train_test_split(Xall, yall, test_size=0.5, stratify=yall, random_state=0)
intra = {}
for name in ["Logistic Regression", "Random Forest", "Gradient Boosting", MAIN]:
    if name in intra: continue
    est = tuned[name].best_estimator_
    from sklearn.base import clone
    m_ = clone(est).fit(Xa, ya)
    intra[name] = EV.binary_metrics(yb, m_.predict(Xb))
intra_df = pd.concat({"intra-patient (random 50/50 split)": pd.DataFrame(intra).T[["Acc", "Se (recall)", "+P (precision)", "F1"]],
                      "inter-patient (DS1 → DS2)": res_exp.loc[list(intra), ["Acc", "Se (recall)", "+P (precision)", "F1"]]})
savetab(intra_df, "tab12_intra_vs_inter")
intra_df.round(3)

# %% [markdown]
# ### 5.3 Training with labels obtained from clustering
# The classifiers are now trained on DS1 with **pseudo-labels** derived from the clusters,
# and evaluated on DS2 with the expert labels (the only ground truth). Input features (S*),
# hyper-parameters and models are kept identical: **only the source of the training labels
# changes**. The clusters are computed on the label-free temporal+morphological representation.
#
# | Label source | expert labels used | rule |
# |---|---|---|
# | Expert annotations | 50 969 (all) | reference |
# | K-means k=2 | 0 | largest cluster = normal, other = abnormal |
# | K-means k=8, largest = normal | 0 | largest cluster = normal, the 7 others = abnormal |
# | GMM k=2 | 0 | largest component = normal |
# | Cluster-then-label (k=128, 3 beats/cluster) | 384 | a cardiologist labels 3 random beats per cluster, majority propagated to the cluster |
# | Cluster majority oracle (k=128) | 50 969 | each cluster takes the majority of its true labels (upper bound of what the clusters can express) |

# %%
t0 = time.time()
km128 = KMeans(128, n_init=3, random_state=0).fit(Zc1)
gmm2 = GaussianMixture(2, covariance_type="full", random_state=0, n_init=3).fit(Zc1)
pseudo = {
    "Expert annotations": (y1, len(y1)),
    "K-means k=2 (0 labels)": (CL.minority_is_abnormal(km2.labels_), 0),
    "K-means k=8, largest=normal (0 labels)": (CL.minority_is_abnormal(km8.labels_), 0),
    "GMM k=2 (0 labels)": (CL.minority_is_abnormal(gmm2.predict(Zc1)), 0),
}
y_ctl, used = CL.cluster_then_label(km128.labels_, y1, m=3, seed=0)
pseudo[f"Cluster-then-label k=128 ({used} labels)"] = (y_ctl, used)
pseudo["Cluster majority oracle k=128"] = (CL.oracle_majority(km128.labels_, y1), len(y1))
print(f"{time.time()-t0:.0f}s")

from sklearn.metrics import cohen_kappa_score
qual = pd.DataFrame({nm: {"expert labels used": n, "% labelled abnormal": 100 * yp.mean(),
                           "agreement with expert": (yp == y1).mean(), "Cohen kappa": cohen_kappa_score(y1, yp),
                           "Se vs expert": yp[y1 == 1].mean(), "Sp vs expert": 1 - yp[y1 == 0].mean()}
                     for nm, (yp, n) in pseudo.items()}).T
savetab(qual, "tab13_pseudo_label_quality")
qual.round(3)

# %%
from sklearn.base import clone
t0 = time.time()
rows, preds_src = [], {}
for src, (yp, n) in pseudo.items():
    for name, gs in tuned.items():
        est = clone(gs.best_estimator_)
        Xtr, ytr = X1, yp
        if name.startswith("SVM"):
            s = M.stratified_subsample(yp, g1, M.SVM_MAX_TRAIN); Xtr, ytr = X1[s], yp[s]
        est.fit(Xtr, ytr)
        p = est.predict(X2)
        preds_src[(src, name)] = (p, M.decision_scores(est, X2))
        rows.append({"label source": src, "model": name, **EV.binary_metrics(y2, p)})
    print(f"{src:45s} done ({time.time()-t0:.0f}s)")
res_src = pd.DataFrame(rows)
savetab(res_src, "tab14_test_by_label_source")
res_src.pivot(index="label source", columns="model", values="F1").loc[list(pseudo)].round(3)

# %%
pv = res_src.pivot(index="label source", columns="model", values="F1").loc[list(pseudo)]
fig, ax = plt.subplots(figsize=(10, 4))
w = 0.16
for i, mname in enumerate(pv.columns):
    ax.bar(np.arange(len(pv)) + (i - 2) * w, pv[mname], w * 0.92, color=PALETTE[i], label=mname)
import textwrap
ax.set_xticks(np.arange(len(pv))); ax.set_xticklabels([textwrap.fill(s, 18) for s in pv.index], fontsize=8)
ax.set_ylabel("F1 on DS2 (expert labels)"); ax.set_title("Test performance according to the source of the training labels")
ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
save(fig, "fig13_label_sources")

# %% [markdown]
# ### 5.4 Impact of the amount of labelled data
# Same labelling budget *n* (number of beats a cardiologist has to annotate), two strategies:
# * **random annotation**: n beats of DS1 drawn at random are labelled, the classifier is trained on these n beats only;
# * **cluster-then-label**: k-means with k = n/3 clusters on all DS1 beats (unlabelled), 3 beats labelled per
#   cluster, labels propagated, classifier trained on all 50 969 pseudo-labelled beats.
#
# Classifier: gradient boosting (fast, no scaling issue), 5 repetitions with different random seeds.

# %%
budgets = [24, 48, 96, 192, 384, 768, 1536, 3072]
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
def fit_eval(X, y):
    if len(np.unique(y)) < 2:
        return f1_score(y2, np.full(len(y2), y[0]))
    m_ = HGB(class_weight="balanced", random_state=0, min_samples_leaf=min(20, max(2, len(y) // 20))).fit(X, y)
    return f1_score(y2, m_.predict(X2))
t0 = time.time()
rows = []
for nb in budgets:
    k_ = nb // 3
    km_ = KMeans(k_, n_init=1, random_state=0).fit(Zc1).labels_
    for seed in range(5):
        r_ = np.random.default_rng(seed)
        idx = r_.choice(len(y1), nb, replace=False)
        rows.append({"budget": nb, "seed": seed, "strategy": "random annotation", "F1": fit_eval(X1[idx], y1[idx])})
        ypl, _ = CL.cluster_then_label(km_, y1, m=3, seed=seed)
        rows.append({"budget": nb, "seed": seed, "strategy": "cluster-then-label", "F1": fit_eval(X1, ypl)})
    print(nb, f"{time.time()-t0:.0f}s")
budget_df = pd.DataFrame(rows)
savetab(budget_df, "tab15_label_budget")
full_f1 = f1_score(y2, HGB(class_weight="balanced", random_state=0).fit(X1, y1).predict(X2))
zero_f1 = res_src.query("`label source`=='K-means k=2 (0 labels)' and model=='Gradient Boosting'").F1.iloc[0]
agg = budget_df.groupby(["strategy", "budget"]).F1.agg(["mean", "std"]).reset_index()
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, (stg, gdf) in enumerate(agg.groupby("strategy", sort=False)):
    ax.plot(gdf.budget, gdf["mean"], "o-", color=PALETTE[i], label=stg)
    ax.fill_between(gdf.budget, gdf["mean"] - gdf["std"], gdf["mean"] + gdf["std"], color=PALETTE[i], alpha=0.15, linewidth=0)
ax.axhline(full_f1, color=INK2, ls="--", lw=1, label=f"all {len(y1)} expert labels (F1={full_f1:.3f})")
ax.axhline(zero_f1, color=PALETTE[3], ls=":", lw=1.4, label=f"0 labels, k-means k=2 pseudo-labels (F1={zero_f1:.3f})")
ax.set_xscale("log", base=2); ax.set_xticks(budgets); ax.set_xticklabels(budgets)
ax.set_xlabel("number of expert-labelled beats (budget)"); ax.set_ylabel("F1 on DS2"); ax.legend(loc="lower right", fontsize=8)
ax.set_title("Impact of the amount of labelled data (gradient boosting, mean ± std over 5 seeds)")
save(fig, "fig14_label_budget")
agg.pivot(index="budget", columns="strategy", values="mean").round(3)

# %% [markdown]
# ## 6. Evaluation and comparison
# We compare in detail three representative scenarios with the model selected by cross-validation:
# **expert labels**, **cluster-then-label (384 labels)** and **k-means k=2 (no label)**.

# %%
ctl_name = [s for s in pseudo if s.startswith("Cluster-then-label")][0]
scen = {"Expert labels": "Expert annotations", "Cluster-then-label (384 labels)": ctl_name, "K-means k=2 (0 labels)": "K-means k=2 (0 labels)"}
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
rows = []
for ax, (lbl, src) in zip(axes, scen.items()):
    p, s = preds_src[(src, MAIN)]
    cm = confusion_matrix(y2, p)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["normal", "abnormal"], yticklabels=["normal", "abnormal"])
    ax.set_xlabel("predicted"); ax.set_ylabel("expert"); ax.set_title(lbl, fontsize=10)
    met = EV.binary_metrics(y2, p, s)
    lo, hi = EV.bootstrap_ci(y2, p, g2, f1_score, n_boot=1000)
    lo_se, hi_se = EV.bootstrap_ci(y2, p, g2, lambda a, b_: np.mean(b_[a == 1]), n_boot=1000)
    rows.append({"scenario": lbl, **met, "F1 95% CI": f"[{lo:.3f}, {hi:.3f}]", "Se 95% CI": f"[{lo_se:.3f}, {hi_se:.3f}]"})
fig.suptitle(f"Confusion matrices on DS2 — {MAIN}", y=1.02); fig.tight_layout()
save(fig, "fig15_confusion")
final = pd.DataFrame(rows).set_index("scenario")
savetab(final, "tab16_final_comparison")
final.round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, (lbl, src) in enumerate(scen.items()):
    p, s = preds_src[(src, MAIN)]
    fpr, tpr, _ = roc_curve(y2, s); pr, rc, _ = precision_recall_curve(y2, s)
    ax[0].plot(fpr, tpr, color=PALETTE[i], label=f"{lbl} (AUC={final.loc[lbl, 'ROC-AUC']:.3f})")
    ax[1].plot(rc, pr, color=PALETTE[i], label=f"{lbl} (AP={final.loc[lbl, 'PR-AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], color=INK2, ls=":", lw=1); ax[1].axhline(y2.mean(), color=INK2, ls=":", lw=1)
ax[0].set_xlabel("1 − specificity"); ax[0].set_ylabel("sensitivity"); ax[0].set_title("ROC curves (DS2)")
ax[1].set_xlabel("recall (Se)"); ax[1].set_ylabel("precision (+P)"); ax[1].set_title("Precision–recall curves (DS2)")
for a_ in ax: a_.legend(fontsize=8, loc="lower right" if a_ is ax[0] else "lower left")
fig.tight_layout(); save(fig, "fig16_roc_pr")

# %%
# Which abnormal beat types are detected?
det = pd.DataFrame({lbl: EV.recall_per_type(preds_src[(src, MAIN)][0], meta2.symbol.values) for lbl, src in scen.items()})
det["n (DS2)"] = meta2.symbol.value_counts()
det = det.loc[[s for s in ["N", "L", "R", "A", "a", "J", "j", "V", "E", "F"] if s in det.index]]
savetab(det, "tab17_detection_per_type")
fig, ax = plt.subplots(figsize=(10, 3.4))
w = 0.27
for i, lbl in enumerate(scen):
    ax.bar(np.arange(len(det)) + (i - 1) * w, det[lbl], w * 0.92, color=PALETTE[i], label=lbl)
ax.set_xticks(np.arange(len(det))); ax.set_xticklabels([f"{s}\n(n={n})" for s, n in zip(det.index, det["n (DS2)"])], fontsize=8)
ax.set_ylabel("fraction predicted abnormal"); ax.set_title(f"Detection rate per beat type on DS2 ({MAIN}); for N this is the false-positive rate")
ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
save(fig, "fig17_detection_per_type")
det.round(3)

# %%
# Statistical comparison of the scenarios (McNemar test on the same DS2 beats)
pe = preds_src[("Expert annotations", MAIN)][0]
rows = []
for lbl, src in list(scen.items())[1:]:
    st, pval, n01, n10 = EV.mcnemar(y2, pe, preds_src[(src, MAIN)][0])
    rows.append({"comparison": f"Expert vs {lbl}", "beats only expert-model correct": n01,
                 "beats only other correct": n10, "chi2": st, "p-value": pval})
mc = pd.DataFrame(rows).set_index("comparison")
savetab(mc, "tab18_mcnemar")
mc

# %%
# Per-record F1 of the expert-trained model: performance is very patient dependent
pr_rows = []
for r in C.DS2:
    m_ = g2 == r
    pr_rows.append({"record": r, "n": m_.sum(), "% abnormal": 100 * y2[m_].mean(),
                    "Se": pe[m_][y2[m_] == 1].mean() if y2[m_].sum() else np.nan,
                    "Sp": 1 - pe[m_][y2[m_] == 0].mean() if (1 - y2[m_]).sum() else np.nan,
                    "accuracy": (pe[m_] == y2[m_]).mean()})
per_rec_res = pd.DataFrame(pr_rows).set_index("record")
savetab(per_rec_res, "tab19_per_record_results")
per_rec_res.round(3)

# %% [markdown]
# ### 6.1 Complementary analysis: AAMI definition of "abnormal"
# In the AAMI convention, bundle-branch-block and escape beats belong to the "N" super-class.
# We repeat the expert-label experiment with *abnormal = S + V + F* to see how much of the
# difficulty comes from the L/R beats.

# %%
ya1, ya2 = (meta1.aami != "N").astype(int).to_numpy(), (meta2.aami != "N").astype(int).to_numpy()
est = clone(tuned[MAIN].best_estimator_)
if MAIN.startswith("SVM"):
    s = M.stratified_subsample(ya1, g1, M.SVM_MAX_TRAIN); est.fit(X1[s], ya1[s])
else:
    est.fit(X1, ya1)
pa = est.predict(X2)
aami_res = pd.DataFrame({"abnormal = all non-N symbols (main task)": res_exp.loc[MAIN],
                         "abnormal = AAMI S+V+F": pd.Series(EV.binary_metrics(ya2, pa, M.decision_scores(est, X2)))}).T
savetab(aami_res, "tab20_aami_definition")
print("AAMI detection rate per class:", EV.recall_per_type(pa, meta2.aami.values).round(3).to_dict())
aami_res.round(3)

# %% [markdown]
# ## Summary of the results
#
# | | Expert labels (50 969) | Cluster-then-label (384 labels) | K-means k=2 (0 labels) |
# |---|---|---|---|
# | Test F1 (DS2), random forest | 0.509 | **0.548** | 0.466 |
# | Sensitivity / specificity | 0.41 / 0.92 | 0.44 / 0.94 | 0.58 / 0.67 |
# | F1 95 % CI (bootstrap over patients) | [0.26, 0.71] | [0.29, 0.73] | [0.22, 0.68] |
#
# * Inter-patient evaluation is much harsher than a random split (F1 0.51 vs 0.82 for the random forest).
# * Cluster-then-label (k-means k=128, 3 annotated beats per cluster) reproduces the expert labels at 97 % and gives a
#   classifier at least as good as the full annotation, for every model; differences are not significant at patient level.
# * The automatic feature selection kept 3 QRS-shape features and no RR feature, so atrial premature beats are missed.
#   A post-hoc diagnostic (`scripts/posthoc_feature_set_ablation.py`, table `tab21`) shows that the temporal +
#   morphological set would reach F1 = 0.60 on DS2, although patient-wise CV on DS1 did not prefer it.
#
# The full discussion is in the project report.

# %%
print(f"Total running time: {(time.time() - T0) / 60:.1f} min")
