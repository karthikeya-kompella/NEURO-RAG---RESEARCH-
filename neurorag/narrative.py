"""Rule-based text summary of a recording, fed to the retriever and the LLM.

v2 fixes: FAA direction (positive = left-frontal activity = approach),
band powers printed in µV², and the stress level described as a heuristic
index rather than an assessment.
"""
import numpy as np

from . import config
from .features import Recording


def stress_level(index: float) -> str:
    if index > 0.6:
        return "HIGH"
    if index > 0.35:
        return "MODERATE"
    return "LOW"


def generate_narrative(rec: Recording, hide_condition: bool = False) -> str:
    bm, bp = rec.biomarkers, rec.band_powers
    cond = "UNKNOWN" if hide_condition else rec.condition
    lines = [f"EEG summary | condition: {cond} | clean epochs: "
             f"{rec.n_good_epochs}/{rec.n_epochs}"
             + (" | LOW SIGNAL QUALITY" if rec.low_quality else "")]

    faa = bm["frontal_alpha_asymmetry"]
    if faa > 0.2:
        lines.append(f"Frontal asymmetry: FAA={faa:+.3f} — relatively greater left-frontal "
                     "activity, associated with approach motivation / positive affect.")
    elif faa < -0.2:
        lines.append(f"Frontal asymmetry: FAA={faa:+.3f} — relatively greater right-frontal "
                     "activity, associated with withdrawal / negative affect.")
    else:
        lines.append(f"Frontal asymmetry: FAA={faa:+.3f} — roughly symmetric.")

    tar = bm["theta_alpha_ratio"]
    if tar > 1.5:
        lines.append(f"Theta/alpha ratio: {tar:.2f} — high; associated with fatigue or high workload.")
    elif tar < 0.8:
        lines.append(f"Theta/alpha ratio: {tar:.2f} — low; relaxed, alert wakefulness.")
    else:
        lines.append(f"Theta/alpha ratio: {tar:.2f} — moderate.")

    ei = bm["engagement_index"]
    if ei > 1.2:
        lines.append(f"Engagement index: {ei:.2f} — high cognitive engagement.")
    elif ei < 0.6:
        lines.append(f"Engagement index: {ei:.2f} — low engagement / relaxation.")
    else:
        lines.append(f"Engagement index: {ei:.2f} — moderate engagement.")

    spectral = " | ".join(
        f"{b}={np.mean(list(bp[b].values())):.2f}" for b in config.BANDS
    )
    lines.append(f"Mean band power (µV²): {spectral}")
    idx = bm["stress_index"]
    lines.append(f"Heuristic stress index: {idx:.3f} ({stress_level(idx)}; unvalidated rule-based score).")
    return "\n".join(lines)
