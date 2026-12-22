# Project II — ECG Beat Classification (MIT-BIH Arrhythmia Database)

Machine-learning pipeline that classifies individual heartbeats as **normal** or **abnormal**,
explored first without labels (clustering) and then with supervised classifiers trained either on
the expert annotations or on labels obtained from clustering.

## Repository layout

```
ecg-beat-classification/
├── README.md
├── requirements.txt
├── run_all.sh                     # executes the notebook end-to-end
├── scripts/
│   └── posthoc_feature_set_ablation.py  # diagnostic of Section 8.4 of the report (tab21)
├── data/
│   ├── mitdb/                     # raw MIT-BIH files (.dat/.hea/.atr), downloaded automatically
│   └── processed/                 # cached segmented beats (created at first run)
├── src/                           # reusable code
│   ├── config.py                  # paths, constants, DS1/DS2 split, label mapping
│   ├── data_loading.py            # download + reading with wfdb
│   ├── preprocessing.py           # step 1: filtering, segmentation, RR intervals
│   ├── features.py                # step 2: RR / morphological / statistical / wavelet / raw features
│   ├── clustering.py              # step 3: k selection, external indices, pseudo-labels
│   ├── selection.py               # step 4: MI, ANOVA, RF, L1 rankings, correlation filter, PCA
│   ├── models.py                  # step 5: 5 classifiers + patient-wise GridSearchCV
│   ├── evaluation.py              # step 6: metrics, record-level bootstrap, McNemar
│   └── plotting.py                # common figure style
├── notebooks/
│   ├── ECG_beat_classification.ipynb   # executed notebook (all outputs)
│   └── ECG_beat_classification.py      # same notebook as a plain script (jupytext percent format)
└── results/
    ├── figures/                   # fig01 … fig17 (PNG, used in the report)
    └── tables/                    # tab01 … tab21 (CSV) + selected_features.csv
```

## How to run

```bash
pip install -r requirements.txt
bash run_all.sh                                   # ~30 min on a 2-core laptop
python scripts/posthoc_feature_set_ablation.py    # ~15 min, optional diagnostic
```

The data (~100 MB) are downloaded from PhysioNet at the first run
(`wfdb.dl_database("mitdb")`). To use a local copy, set `MITDB_DIR=/path/to/mitdb`.

## Protocol in short

* Lead MLII, paced records (102, 104, 107, 217) excluded (AAMI EC57).
* **Inter-patient split** of de Chazal et al. (2004): train on DS1 (22 patients), test on DS2 (22 other patients).
* Normal = annotation `N`; abnormal = all other beat types (L, R, A, a, J, S, j, e, V, E, F).
* Preprocessing: median-filter baseline removal (200 ms + 600 ms), 40 Hz zero-phase Butterworth low-pass,
  252-sample window (−250/+450 ms) around each annotated R peak.
* 138 features: 9 RR, 20 morphological, 14 statistical, 32 wavelet (db4), 63 raw samples.
* All model choices by **GroupKFold cross-validation on the DS1 records**; DS2 is used once.
* Label sources for training: expert annotations, k-means (k=2), k-means (k=8), GMM (k=2),
  cluster-then-label (k=128, 3 expert labels per cluster), cluster-majority oracle.

## Main results (test set DS2, 22 unseen patients, random forest)

| Training labels | Expert labels used | F1 | Se | Sp |
|---|---|---|---|---|
| Expert annotations | 50 969 | 0.509 | 0.41 | 0.92 |
| Cluster-then-label (k=128, 3 beats/cluster) | 384 | 0.548 | 0.44 | 0.94 |
| K-means k=2, largest cluster = normal | 0 | 0.466 | 0.58 | 0.67 |

Same model with a random (intra-patient) split: F1 = 0.82, which shows how optimistic that protocol is.

## Reference

Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng. Med. Biol. 20(3):45–50, 2001.
Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220, 2000.
