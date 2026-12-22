"""
Step 2 - Feature extraction and beat representation.

Five families of descriptors are computed for every beat:

    rr_*     temporal features (RR intervals, normalised by the patient's rhythm)
    mor_*    morphological features (QRS width, amplitudes, P/T waves, slopes,
             similarity with the record's dominant beat)
    st_*     statistical features of the waveform (moments, energy, ...)
    wt_*     discrete wavelet transform (Daubechies-4, 4 levels)
    raw_*    raw waveform down-sampled to 90 Hz (63 samples) - "learned
             representation" baseline, no hand-crafting at all

The family prefix is used later to compare representations.
"""
import numpy as np
import pandas as pd
import pywt
from scipy.stats import skew, kurtosis

from . import config as C

R = C.PRE_R                       # index of the R peak inside a beat window
ms = lambda x: int(round(x * C.FS / 1000))   # milliseconds -> samples


# --------------------------------------------------------------------------
# temporal features
# --------------------------------------------------------------------------
def rr_features(meta: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=meta.index)
    f["rr_pre"] = meta["pre_rr"]
    f["rr_post"] = meta["post_rr"]
    f["rr_local"] = meta["local_rr"]
    f["rr_avg"] = meta["avg_rr"]
    # normalised versions: remove inter-patient differences of heart rate
    f["rr_pre_norm"] = meta["pre_rr"] / meta["avg_rr"]
    f["rr_post_norm"] = meta["post_rr"] / meta["avg_rr"]
    f["rr_local_norm"] = meta["local_rr"] / meta["avg_rr"]
    f["rr_ratio"] = meta["post_rr"] / meta["pre_rr"]        # compensatory pause
    f["rr_pre_minus_local"] = (meta["pre_rr"] - meta["local_rr"]) / meta["avg_rr"]
    return f


# --------------------------------------------------------------------------
# morphological features
# --------------------------------------------------------------------------
def _qrs_bounds(beat, thr_ratio=0.15):
    """QRS onset/offset from the absolute derivative (simple threshold method)."""
    lo, hi = R - ms(120), R + ms(160)
    d = np.abs(np.diff(beat[lo:hi]))
    thr = thr_ratio * d.max() if d.max() > 0 else 0
    above = np.where(d > thr)[0]
    if len(above) == 0:
        return R - ms(40), R + ms(40)
    return lo + above[0], lo + above[-1] + 1


def morphological_features(beats: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    n = len(beats)
    out = {k: np.zeros(n) for k in [
        "mor_r_amp", "mor_q_amp", "mor_s_amp", "mor_qrs_ptp", "mor_qrs_width",
        "mor_qrs_energy", "mor_qrs_area", "mor_qrs_abs_area", "mor_max_upslope",
        "mor_max_downslope", "mor_p_amp", "mor_p_ptp", "mor_t_amp", "mor_t_pos",
        "mor_t_abs_amp", "mor_r_pos_shift", "mor_qrs_t_ratio"]}
    for i, b in enumerate(beats):
        on, off = _qrs_bounds(b)
        qrs = b[on:off]
        w = b[R - ms(60): R + ms(80)]
        out["mor_r_amp"][i] = b[R]
        out["mor_q_amp"][i] = b[R - ms(60): R].min()
        out["mor_s_amp"][i] = b[R: R + ms(80)].min()
        out["mor_qrs_ptp"][i] = np.ptp(w)
        out["mor_qrs_width"][i] = (off - on) * 1000 / C.FS          # ms
        out["mor_qrs_energy"][i] = np.sum(qrs ** 2)
        out["mor_qrs_area"][i] = np.sum(qrs) / C.FS
        out["mor_qrs_abs_area"][i] = np.sum(np.abs(qrs)) / C.FS
        d = np.diff(w) * C.FS
        out["mor_max_upslope"][i] = d.max()
        out["mor_max_downslope"][i] = d.min()
        p = b[R - ms(250): R - ms(70)]                                # P-wave window
        out["mor_p_amp"][i] = p.max() - np.median(b[:ms(30)])
        out["mor_p_ptp"][i] = np.ptp(p)
        t = b[R + ms(120):]                                          # T-wave window
        k = np.argmax(np.abs(t))
        out["mor_t_amp"][i] = t[k]
        out["mor_t_abs_amp"][i] = abs(t[k])
        out["mor_t_pos"][i] = (k + ms(120)) * 1000 / C.FS
        out["mor_r_pos_shift"][i] = (np.argmax(np.abs(w)) - ms(60)) * 1000 / C.FS
        out["mor_qrs_t_ratio"][i] = np.ptp(w) / (abs(t[k]) + 1e-3)
    f = pd.DataFrame(out, index=meta.index)

    # Similarity with the dominant (median) beat of the same record.
    # Built without labels, as a Holter system would do.
    corr = np.zeros(n)
    dist = np.zeros(n)
    for rec, idx in meta.groupby("record").indices.items():
        tpl = np.median(beats[idx], axis=0)
        B = beats[idx]
        Bc = B - B.mean(1, keepdims=True)
        tc = tpl - tpl.mean()
        corr[idx] = (Bc @ tc) / (np.linalg.norm(Bc, axis=1) * np.linalg.norm(tc) + 1e-12)
        dist[idx] = np.linalg.norm(B - tpl, axis=1) / np.sqrt(B.shape[1])
        qrs_tpl = tpl[R - ms(60): R + ms(80)]
        Bq = B[:, R - ms(60): R + ms(80)]
        Bqc, tqc = Bq - Bq.mean(1, keepdims=True), qrs_tpl - qrs_tpl.mean()
        f.loc[f.index[idx], "mor_qrs_template_corr"] = (Bqc @ tqc) / (
            np.linalg.norm(Bqc, axis=1) * np.linalg.norm(tqc) + 1e-12)
    f["mor_template_corr"] = corr
    f["mor_template_dist"] = dist
    return f


# --------------------------------------------------------------------------
# statistical features
# --------------------------------------------------------------------------
def statistical_features(beats: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    qrs = beats[:, R - ms(60): R + ms(80)]
    f = pd.DataFrame(index=meta.index)
    f["st_mean"] = beats.mean(1)
    f["st_std"] = beats.std(1)
    f["st_skew"] = skew(beats, axis=1)
    f["st_kurt"] = kurtosis(beats, axis=1)
    f["st_min"] = beats.min(1)
    f["st_max"] = beats.max(1)
    f["st_ptp"] = np.ptp(beats, axis=1)
    f["st_mad"] = np.median(np.abs(beats - np.median(beats, 1, keepdims=True)), 1)
    f["st_energy"] = np.sum(beats ** 2, 1)
    f["st_qrs_std"] = qrs.std(1)
    f["st_qrs_skew"] = skew(qrs, axis=1)
    f["st_qrs_kurt"] = kurtosis(qrs, axis=1)
    zc = np.diff(np.sign(beats - beats.mean(1, keepdims=True)), axis=1) != 0
    f["st_zero_cross"] = zc.sum(1)
    # spectral entropy of the beat (normalised power spectrum)
    P = np.abs(np.fft.rfft(beats - beats.mean(1, keepdims=True), axis=1)) ** 2
    P = P / (P.sum(1, keepdims=True) + 1e-12)
    f["st_spec_entropy"] = -(P * np.log2(P + 1e-12)).sum(1)
    return f


# --------------------------------------------------------------------------
# wavelet features
# --------------------------------------------------------------------------
def wavelet_features(beats: np.ndarray, meta: pd.DataFrame, wavelet="db4", level=4):
    coeffs = pywt.wavedec(beats, wavelet, level=level, axis=1)   # [A4, D4, D3, D2, D1]
    names = ["A4", "D4", "D3", "D2", "D1"]
    f = pd.DataFrame(index=meta.index)
    energies = np.stack([np.sum(c ** 2, 1) for c in coeffs], 1)
    rel = energies / energies.sum(1, keepdims=True)
    for j, nm in enumerate(names):
        f[f"wt_relE_{nm}"] = rel[:, j]
        f[f"wt_std_{nm}"] = coeffs[j].std(1)
    # approximation coefficients = smoothed, compressed morphology (~22 values)
    for k in range(coeffs[0].shape[1]):
        f[f"wt_A4_{k:02d}"] = coeffs[0][:, k]
    return f


# --------------------------------------------------------------------------
# raw representation
# --------------------------------------------------------------------------
def raw_features(beats: np.ndarray, meta: pd.DataFrame, step: int = 4) -> pd.DataFrame:
    X = beats[:, ::step]
    return pd.DataFrame(X, index=meta.index, columns=[f"raw_{i:02d}" for i in range(X.shape[1])])


def extract_all(beats, meta) -> pd.DataFrame:
    F = pd.concat([rr_features(meta), morphological_features(beats, meta),
                   statistical_features(beats, meta), wavelet_features(beats, meta),
                   raw_features(beats, meta)], axis=1)
    return F.replace([np.inf, -np.inf], np.nan).fillna(F.median(numeric_only=True))


FAMILIES = {
    "Temporal (RR)": "rr_",
    "Morphological": "mor_",
    "Statistical": "st_",
    "Wavelet (db4)": "wt_",
    "Raw waveform": "raw_",
}


def family_columns(F: pd.DataFrame, prefixes) -> list:
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    return [c for c in F.columns if any(c.startswith(p) for p in prefixes)]


HANDCRAFTED = ["rr_", "mor_", "st_", "wt_"]
