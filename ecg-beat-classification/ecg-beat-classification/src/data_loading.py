"""
Loading of the MIT-BIH Arrhythmia Database with the `wfdb` package.

If the files are not present locally they are downloaded from PhysioNet
(https://physionet.org/content/mitdb/1.0.0/).
"""
from pathlib import Path
import numpy as np
import wfdb

from . import config as C


def download_mitdb(dest: Path = C.DATA_DIR) -> None:
    """Download the full database (~100 MB) from PhysioNet if needed."""
    dest = Path(dest)
    if (dest / "100.dat").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MIT-BIH into {dest} ...")
    wfdb.dl_database("mitdb", dl_dir=str(dest))


def load_record(rec: int, data_dir: Path = C.DATA_DIR):
    """Return (signal of the MLII lead in mV, annotation sample indices, symbols)."""
    path = str(Path(data_dir) / str(rec))
    record = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    # Record 114 has its leads swapped, so the lead is chosen by name.
    ch = record.sig_name.index(C.LEAD) if C.LEAD in record.sig_name else 0
    sig = record.p_signal[:, ch].astype(np.float64)
    return sig, np.asarray(ann.sample), np.asarray(ann.symbol)


def record_info(rec: int, data_dir: Path = C.DATA_DIR) -> dict:
    """Header information (age, sex, medications) used for the data description."""
    h = wfdb.rdheader(str(Path(data_dir) / str(rec)))
    return {"record": rec, "fs": h.fs, "n_samples": h.sig_len,
            "leads": ",".join(h.sig_name), "comments": " | ".join(h.comments)}
