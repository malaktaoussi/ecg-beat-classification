"""
Step 1 - Data preprocessing.

1. Baseline-wander removal with two cascaded median filters (200 ms and
   600 ms), as in de Chazal et al. (2004).
2. Removal of high-frequency noise (EMG, 60 Hz power line) with a
   zero-phase 4th-order Butterworth low-pass filter (fc = 40 Hz).
3. Segmentation of each beat around the annotated R peak
   ([-250 ms, +450 ms] -> 252 samples).
4. Computation of RR intervals (needed for temporal features).
"""
import numpy as np
import pandas as pd
from scipy.signal import medfilt, butter, filtfilt

from . import config as C
from .data_loading import load_record


def remove_baseline(sig: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """Estimate the baseline with median filters of 200 ms then 600 ms and subtract it."""
    w1 = int(0.2 * fs) | 1          # odd window length
    w2 = int(0.6 * fs) | 1
    baseline = medfilt(medfilt(sig, w1), w2)
    return sig - baseline


def lowpass(sig: np.ndarray, fs: int = C.FS, fc: float = 40.0, order: int = 4) -> np.ndarray:
    b, a = butter(order, fc / (fs / 2), btype="low")
    return filtfilt(b, a, sig)       # zero-phase: no distortion of the wave timing


def preprocess_signal(sig: np.ndarray, fs: int = C.FS) -> np.ndarray:
    return lowpass(remove_baseline(sig, fs), fs)


def segment_record(rec: int, data_dir=C.DATA_DIR):
    """
    Filter one record and cut every annotated beat.

    Returns
    -------
    beats : (n_beats, BEAT_LEN) array, filtered waveforms in mV
    meta  : DataFrame with record, R position, symbol, AAMI class, binary label
            and the RR intervals (in seconds).
    """
    raw, samples, symbols = load_record(rec, data_dir)
    sig = preprocess_signal(raw)

    # RR intervals are computed on *all* beat annotations (before filtering
    # the symbols) so that the neighbouring-beat information is correct.
    is_beat = np.isin(symbols, C.BEAT_SYMBOLS + ["Q", "/", "f"])
    b_samp, b_sym = samples[is_beat], symbols[is_beat]
    rr = np.diff(b_samp) / C.FS
    pre_rr = np.r_[np.nan, rr]
    post_rr = np.r_[rr, np.nan]

    # local average RR over the 10 previous beats (causal, like a real monitor)
    local_rr = pd.Series(pre_rr).rolling(10, min_periods=1).mean().to_numpy()
    # average RR of the surrounding 5 minutes (patient-specific heart-rate normalisation)
    t = b_samp / C.FS
    avg5 = np.array([np.nanmean(pre_rr[(t >= ti - 150) & (t <= ti + 150)]) for ti in t])

    beats, rows = [], []
    for i, (s, sym) in enumerate(zip(b_samp, b_sym)):
        if sym not in C.BEAT_SYMBOLS:            # drop Q, paced beats
            continue
        if i == 0 or i == len(b_samp) - 1:       # need both RR neighbours
            continue
        a, b = s - C.PRE_R, s + C.POST_R
        if a < 0 or b > len(sig):
            continue
        beats.append(sig[a:b])
        rows.append({
            "record": rec, "r_pos": int(s), "symbol": sym,
            "aami": C.AAMI_MAP[sym], "label": int(sym != C.NORMAL_SYMBOL),
            "pre_rr": pre_rr[i], "post_rr": post_rr[i],
            "local_rr": local_rr[i], "avg_rr": avg5[i],
        })
    return np.asarray(beats), pd.DataFrame(rows)


def build_dataset(records, data_dir=C.DATA_DIR, cache_name=None):
    """Segment a list of records and stack them. Optional .npz cache."""
    if cache_name is not None:
        f = C.CACHE_DIR / f"{cache_name}.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            return d["beats"], pd.DataFrame(d["meta"].tolist())
    all_b, all_m = [], []
    for r in records:
        b, m = segment_record(r, data_dir)
        all_b.append(b)
        all_m.append(m)
    beats, meta = np.vstack(all_b), pd.concat(all_m, ignore_index=True)
    if cache_name is not None:
        np.savez_compressed(f, beats=beats, meta=np.array(meta.to_dict("records")))
    return beats, meta
