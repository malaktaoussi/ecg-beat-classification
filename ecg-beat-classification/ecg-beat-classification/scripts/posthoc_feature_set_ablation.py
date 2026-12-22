"""
Post-hoc ablation (diagnostic only, NOT used for model selection).

The feature-selection protocol of Section 4 of the notebook retained only 3
features (no RR feature). Here the final model (Random Forest, hyper-parameters
tuned in the notebook) is retrained with expert labels on several feature sets
to measure what this choice cost. Patient-wise CV F1 on DS1 is reported next to
the DS2 results, to show whether cross-validation could have detected it.

Run from the project root:  python scripts/posthoc_feature_set_ablation.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score

from src import config as C
from src.preprocessing import build_dataset
from src.features import extract_all, family_columns, HANDCRAFTED
from src import evaluation as EV

b1, m1 = build_dataset(C.DS1, cache_name="DS1")
b2, m2 = build_dataset(C.DS2, cache_name="DS2")
F1, F2 = extract_all(b1, m1), extract_all(b2, m2)
y1, y2, g1 = m1.label.to_numpy(), m2.label.to_numpy(), m1.record.to_numpy()
S_star = pd.read_csv(C.TAB_DIR / "selected_features.csv").iloc[:, 0].tolist()

sets = {
    f"S* (selected, {len(S_star)} features)": S_star,
    "S* + 9 RR features": S_star + family_columns(F1, "rr_"),
    "Temporal + Morphological (29)": family_columns(F1, ["rr_", "mor_"]),
    "All hand-crafted (75)": family_columns(F1, HANDCRAFTED),
    "All features (138)": list(F1.columns),
}


def rf():
    return RandomForestClassifier(200, min_samples_leaf=50, class_weight="balanced_subsample",
                                  n_jobs=2, random_state=C.RANDOM_STATE)


rows = []
for name, cols in sets.items():
    cv = cross_val_score(rf(), F1[cols].to_numpy(), y1, groups=g1, cv=GroupKFold(5), scoring="f1").mean()
    p = rf().fit(F1[cols].to_numpy(), y1).predict(F2[cols].to_numpy())
    det = EV.recall_per_type(p, m2.symbol.values)
    met = EV.binary_metrics(y2, p)
    rows.append({"feature set": name, "CV F1 (DS1)": cv, "Test F1 (DS2)": met["F1"],
                 "Se": met["Se (recall)"], "+P": met["+P (precision)"],
                 "det. A": det["A"], "det. V": det["V"], "det. L": det["L"], "det. R": det["R"]})
    print(rows[-1], flush=True)
out = pd.DataFrame(rows).set_index("feature set")
out.to_csv(C.TAB_DIR / "tab21_posthoc_feature_sets.csv")
print(out.round(3).to_string())
