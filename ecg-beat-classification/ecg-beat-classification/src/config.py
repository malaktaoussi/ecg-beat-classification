"""
Global configuration of the project (paths, constants, record lists).

All the "magic numbers" of the pipeline are gathered here so that the
experiments can be reproduced and modified from a single place.
"""
from pathlib import Path
import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
# The raw MIT-BIH files (.dat/.hea/.atr). Can be overridden with an env var.
DATA_DIR = Path(os.environ.get("MITDB_DIR", ROOT / "data" / "mitdb"))
CACHE_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"
for d in (CACHE_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Signal parameters
# --------------------------------------------------------------------------
FS = 360                     # sampling frequency of MIT-BIH (Hz)
LEAD = "MLII"                # modified limb lead II (present in 46/48 records)
PRE_R = int(0.25 * FS)       # 250 ms before the R peak  -> 90 samples
POST_R = int(0.45 * FS)      # 450 ms after the R peak   -> 162 samples
BEAT_LEN = PRE_R + POST_R    # 252 samples per beat

# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------
ALL_RECORDS = [
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114,
    115, 116, 117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205,
    207, 208, 209, 210, 212, 213, 214, 215, 217, 219, 220, 221, 222, 223,
    228, 230, 231, 232, 233, 234,
]
# Paced records are excluded, as recommended by the AAMI EC57 standard.
PACED_RECORDS = [102, 104, 107, 217]

# Inter-patient split of de Chazal et al. (2004): DS1 = training, DS2 = test.
# No patient appears in both sets.
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203,
       205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214,
       219, 221, 222, 228, 231, 232, 233, 234]

# --------------------------------------------------------------------------
# Annotations
# --------------------------------------------------------------------------
# Beat annotation symbols of MIT-BIH and their AAMI super-class.
# 'Q' (unclassifiable) and the paced symbols are discarded.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",      # normal / BBB / escape
    "A": "S", "a": "S", "J": "S", "S": "S",                # supraventricular ectopic
    "V": "V", "E": "V",                                    # ventricular ectopic
    "F": "F",                                              # fusion
}
BEAT_SYMBOLS = list(AAMI_MAP.keys())

# Binary task used in this project:
#   normal   (0) = beats annotated 'N' by the cardiologists
#   abnormal (1) = every other beat type (L, R, e, j, A, a, J, S, V, E, F)
NORMAL_SYMBOL = "N"
