import sqlite3

import numpy as np
import pytest

from neurorag import config, store
from neurorag.features import FEATURE_NAMES, Recording, band_powers, biomarkers, epoch_mask, feature_vector
from neurorag.llm import faithfulness
from neurorag.narrative import generate_narrative
from neurorag.retrieval import Retriever, majority_condition


def bp_with(alpha_af3=1.0, alpha_af4=1.0):
    bp = {b: {c: 1.0 for c in config.EEG_CHANNELS} for b in config.BANDS}
    bp["alpha"]["AF3"], bp["alpha"]["AF4"] = alpha_af3, alpha_af4
    return bp


def test_faa_sign_follows_alpha_asymmetry():
    # More right (AF4) alpha = less right activity = left-dominant = positive FAA
    assert biomarkers(bp_with(alpha_af3=1.0, alpha_af4=2.0))["frontal_alpha_asymmetry"] > 0
    assert biomarkers(bp_with(alpha_af3=2.0, alpha_af4=1.0))["frontal_alpha_asymmetry"] < 0


def test_only_right_frontal_activity_raises_stress_index():
    # Mirror images: same mean alpha, so TAR and EI are identical; only FAA's sign differs.
    left = biomarkers(bp_with(alpha_af3=1.0, alpha_af4=3.0))["stress_index"]   # FAA > 0
    right = biomarkers(bp_with(alpha_af3=3.0, alpha_af4=1.0))["stress_index"]  # FAA < 0
    assert right - left == pytest.approx(0.4, abs=1e-3)  # full withdrawal term, only on the right


def test_vector_has_35_named_dimensions():
    bp = bp_with()
    assert len(feature_vector(bp, biomarkers(bp))) == 35 == len(FEATURE_NAMES)


def test_band_powers_are_in_microvolts_squared():
    rng = np.random.default_rng(0)
    t = np.arange(config.SFREQ * 4) / config.SFREQ
    signal = 10 * np.sin(2 * np.pi * 10 * t)  # 10 µV, 10 Hz -> alpha power ≈ 50 µV²
    epochs = np.tile(signal, (3, 5, 1)) + rng.normal(0, 0.1, (3, 5, len(t)))
    alpha = band_powers(epochs)["alpha"]["AF3"]
    assert 30 < alpha < 70


def test_noisy_epochs_are_rejected():
    data = np.zeros((5, config.SFREQ * 4 * 10))
    data[:, : config.SFREQ * 4] = 5000  # first epoch: huge artefact (flat offset gives ptp 0)
    data[0, 10] = -5000
    _, good, _, _ = epoch_mask(data, quality=None)
    assert not good[0] and good[1:].all()


def make_case(path, cond, vec):
    return {"file_path": path, "condition": cond, "vector": vec, "narrative": ""}


def test_retrieval_never_returns_the_query_itself():
    cases = [make_case(f"f{i}", "A" if i < 3 else "B", list(np.eye(4)[i % 4] + i * 0.01)) for i in range(6)]
    r = Retriever(cases)
    hits = r.search(cases[0]["vector"], k=5, exclude_path="f0")
    assert all(c["file_path"] != "f0" for _, c in hits)


def test_majority_vote_breaks_ties_by_similarity():
    hits = [(0.9, {"condition": "A"}), (0.1, {"condition": "B"}),
            (0.8, {"condition": "A"}), (0.2, {"condition": "B"})]
    assert majority_condition(hits) == "A"


def test_database_rebuild_does_not_duplicate(tmp_path):
    conn = store.connect(tmp_path / "t.sqlite")
    bp = bp_with()
    rec = Recording(path="x.edf", condition="CMPS", recording_day="2022-01-01",
                    band_powers=bp, biomarkers=biomarkers(bp),
                    vector=feature_vector(bp, biomarkers(bp)), n_epochs=10, n_good_epochs=8)
    for _ in range(3):
        store.upsert(conn, rec, "x.edf")
    assert conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0] == 1


def test_narrative_shows_real_band_power_values():
    bp = {b: {c: 123.4 for c in config.EEG_CHANNELS} for b in config.BANDS}
    rec = Recording(path="x", condition="SCWT", recording_day="d", band_powers=bp,
                    biomarkers=biomarkers(bp), n_epochs=10, n_good_epochs=10)
    text = generate_narrative(rec, hide_condition=True)
    assert "123.40" in text and "SCWT" not in text


def test_faithfulness_checker():
    truth = {"theta_alpha_ratio": 2.5, "frontal_alpha_asymmetry": -0.21, "engagement_index": 0.8}
    good = faithfulness("TAR of 2.50 and FAA = -0.21, EI 0.80", truth)
    bad = faithfulness("TAR is 3.90 while FAA = -0.21", truth)
    assert good["score"] == 1.0
    assert bad["score"] == 0.5 and bad["errors"][0]["biomarker"] == "theta_alpha_ratio"
