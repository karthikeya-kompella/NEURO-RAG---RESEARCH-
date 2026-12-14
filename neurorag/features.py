"""EEG loading, epoching, band powers, biomarkers and the 35-dim feature vector.

Changes from v1 (see README, "What changed in v2"):
- Band powers are reported in µV² (v1 used V², which printed as 0.0000).
- The recording is split into 4 s epochs; noisy epochs are rejected using the
  headset's own quality channel and a peak-to-peak limit; features are the
  median over clean epochs instead of one Welch estimate over the whole file.
- Frontal alpha asymmetry keeps its sign (v1 used abs(FAA) in the stress index).
- The vector really has 35 dimensions (v1 produced 30; the per-channel
  beta/alpha ratios listed in its docstring were never computed).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import welch

from . import config

EPS = 1e-12

FEATURE_NAMES = (
    [f"log_mean_{b}" for b in config.BANDS]
    + [f"rel_alpha_{c}" for c in config.EEG_CHANNELS]
    + [f"rel_beta_{c}" for c in config.EEG_CHANNELS]
    + [f"rel_theta_{c}" for c in config.EEG_CHANNELS]
    + [f"beta_alpha_{c}" for c in config.EEG_CHANNELS]
    + ["theta_alpha_ratio", "frontal_alpha_asymmetry", "engagement_index", "stress_index"]
    + [f"log_alpha_{c}" for c in config.EEG_CHANNELS]
    + ["frontal_beta_asymmetry"]
)
assert len(FEATURE_NAMES) == 35


@dataclass
class Recording:
    path: str
    condition: str
    recording_day: str                     # YYYY-MM-DD, used to group CV folds
    band_powers: dict = field(default_factory=dict)  # band -> channel -> µV²
    biomarkers: dict = field(default_factory=dict)
    vector: list = field(default_factory=list)
    n_epochs: int = 0
    n_good_epochs: int = 0
    mean_quality: float = float("nan")
    low_quality: bool = False


def load_raw(path: str):
    """Return (eeg in µV [5 x n], quality [n] or None, recording day)."""
    import mne

    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    missing = [c for c in config.EEG_CHANNELS if c not in raw.ch_names]
    if missing:
        raise ValueError(f"{path}: missing channels {missing}")

    quality = None
    if "EQ_OVERALL" in raw.ch_names:
        quality = raw.get_data(picks=["EQ_OVERALL"])[0] * 1e6  # stored as µV-scaled numbers

    eeg = raw.copy().pick(config.EEG_CHANNELS)
    eeg.filter(l_freq=0.5, h_freq=45.0, verbose=False)
    eeg.notch_filter(freqs=50.0, verbose=False)
    data_uv = eeg.get_data() * 1e6  # MNE stores volts; convert to µV

    day = str(raw.info["meas_date"])[:10] if raw.info["meas_date"] else "unknown"
    return data_uv, quality, day


def epoch_mask(data_uv: np.ndarray, quality, sfreq: int = config.SFREQ):
    """Split into non-overlapping epochs and mark the clean ones."""
    size = config.EPOCH_SECONDS * sfreq
    n = data_uv.shape[1] // size
    epochs = data_uv[:, : n * size].reshape(data_uv.shape[0], n, size).transpose(1, 0, 2)

    ptp = epochs.max(axis=2) - epochs.min(axis=2)            # (n_epochs, n_channels)
    good = (ptp < config.MAX_PTP_UV).all(axis=1)
    if quality is not None:
        q = quality[: n * size].reshape(n, size).mean(axis=1)
        good &= q >= config.MIN_EEG_QUALITY
        mean_q = float(np.mean(q)) if n else float("nan")
    else:
        mean_q = float("nan")

    low_quality = False
    if good.sum() < config.MIN_GOOD_EPOCHS and n > 0:
        # Too few clean epochs: keep the cleanest half and flag the recording.
        order = np.argsort(ptp.max(axis=1))
        good = np.zeros(n, dtype=bool)
        good[order[: max(1, n // 2)]] = True
        low_quality = True
    return epochs, good, mean_q, low_quality


def band_powers(epochs: np.ndarray, sfreq: int = config.SFREQ) -> dict:
    """Median (over epochs) of Welch band power, per band and channel, in µV²."""
    freqs, psd = welch(epochs, fs=sfreq, nperseg=min(256, epochs.shape[-1]), axis=-1)
    out = {}
    for band, (lo, hi) in config.BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        power = np.trapezoid(psd[..., mask], freqs[mask], axis=-1)  # (epochs, channels)
        med = np.median(power, axis=0)
        out[band] = {ch: float(med[i]) for i, ch in enumerate(config.EEG_CHANNELS)}
    return out


def biomarkers(bp: dict) -> dict:
    mean = {b: float(np.mean(list(bp[b].values()))) for b in config.BANDS}
    tar = mean["theta"] / (mean["alpha"] + EPS)
    # FAA = ln(alpha right) - ln(alpha left). Alpha is inversely related to
    # cortical activity, so FAA > 0 means relatively more LEFT frontal activity
    # (approach / positive affect) and FAA < 0 more RIGHT frontal activity
    # (withdrawal / negative affect).
    faa = float(np.log(bp["alpha"]["AF4"] + EPS) - np.log(bp["alpha"]["AF3"] + EPS))
    ei = mean["beta"] / (mean["alpha"] + mean["theta"] + EPS)

    # Heuristic index, kept for continuity with v1 but now direction-correct:
    # only right-frontal (negative) asymmetry counts towards stress.
    # It is NOT a validated stress measure and is never used as a label.
    withdrawal = max(0.0, -faa)
    stress_index = (
        0.4 * min(withdrawal / 0.5, 1.0)
        + 0.3 * min(tar / 2.0, 1.0)
        + 0.3 * min(ei / 1.5, 1.0)
    )
    return {
        "theta_alpha_ratio": float(tar),
        "frontal_alpha_asymmetry": faa,
        "engagement_index": float(ei),
        "stress_index": round(float(stress_index), 4),
    }


def feature_vector(bp: dict, bm: dict) -> list:
    chans = config.EEG_CHANNELS
    total = {c: sum(bp[b][c] for b in config.BANDS) + EPS for c in chans}
    vec = [float(np.log10(np.mean(list(bp[b].values())) + EPS)) for b in config.BANDS]
    for band in ("alpha", "beta", "theta"):
        vec += [bp[band][c] / total[c] for c in chans]
    vec += [bp["beta"][c] / (bp["alpha"][c] + EPS) for c in chans]
    vec += [bm["theta_alpha_ratio"], bm["frontal_alpha_asymmetry"],
            bm["engagement_index"], bm["stress_index"]]
    vec += [float(np.log10(bp["alpha"][c] + EPS)) for c in chans]
    vec.append(float(np.log(bp["beta"]["AF4"] + EPS) - np.log(bp["beta"]["AF3"] + EPS)))
    assert len(vec) == len(FEATURE_NAMES)
    return [float(v) for v in vec]


def process(path: str, condition: str) -> Recording:
    data_uv, quality, day = load_raw(path)
    epochs, good, mean_q, low_q = epoch_mask(data_uv, quality)
    if good.sum() == 0:
        raise ValueError(f"{path}: no usable epochs")
    bp = band_powers(epochs[good])
    bm = biomarkers(bp)
    return Recording(
        path=path, condition=condition, recording_day=day,
        band_powers=bp, biomarkers=bm, vector=feature_vector(bp, bm),
        n_epochs=int(len(good)), n_good_epochs=int(good.sum()),
        mean_quality=mean_q, low_quality=low_q,
    )
