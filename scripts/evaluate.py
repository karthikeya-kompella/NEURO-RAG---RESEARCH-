"""Leakage-safe evaluation of NeuroRAG v2.

    python scripts/build_db.py      # first
    python scripts/evaluate.py      # writes results/evaluation.json and results/RESULTS.md

What it measures
1. Signal quality per condition (is quality confounded with condition?)
2. Biomarker differences between conditions (Kruskal-Wallis)
3. Whether the heuristic stress index separates stress tasks from relaxing music (AUC)
4. Condition identification from the 35-dim vector:
   - NeuroRAG retrieval (z-scored cosine kNN, k=5, majority vote)
   - baselines: logistic regression, RBF-SVM, random forest
   - a quality-only baseline (if it scores well, the dataset is confounded)
   under three schemes:
   - "v1-style": raw vectors, leave-one-recording-out (how v1 evaluated, minus duplicates)
   - leave-one-recording-out
   - leave-one-recording-day-out (no recording from the same day in train and test)
5. Within-period pairs recorded on the same days (HORROR vs MUSIC, SCWT vs TMCT)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, kruskal
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, permutation_test_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neurorag import config, store  # noqa: E402

SEED = 42
STRESS_TASKS = {"CMPS", "SCWT", "TMCT"}


def models():
    return {
        "NeuroRAG retrieval (kNN, k=5, cosine)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, metric="cosine")),
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, C=0.5, random_state=SEED)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=500, random_state=SEED),
    }


def cross_val_predict(model, X, y, splitter, groups=None):
    pred = np.empty_like(y)
    for tr, te in splitter.split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def scores(y, pred, n_classes):
    acc = accuracy_score(y, pred)
    k = int((y == pred).sum())
    return {
        "accuracy": round(acc, 3),
        "balanced_accuracy": round(balanced_accuracy_score(y, pred), 3),
        "macro_f1": round(f1_score(y, pred, average="macro"), 3),
        "correct": k, "n": int(len(y)),
        "chance": round(1 / n_classes, 3),
        "p_vs_chance": float(f"{binomtest(k, len(y), 1 / n_classes, alternative='greater').pvalue:.3g}"),
    }


def main():
    conn = store.connect()
    rows = store.load_all(conn)
    if not rows:
        sys.exit("Database is empty — run scripts/build_db.py first.")

    X = np.array([r["vector"] for r in rows], dtype=float)
    y = np.array([r["condition"] for r in rows])
    days = np.array([r["recording_day"] for r in rows])
    quality = np.array([[r["mean_quality"], r["n_good_epochs"] / max(r["n_epochs"], 1)]
                        for r in rows], dtype=float)
    quality = np.nan_to_num(quality, nan=np.nanmean(quality[:, 0]))
    conds = sorted(set(y))
    out = {"n_recordings": len(rows), "n_recording_days": int(len(set(days)))}

    # 1. Signal quality per condition
    q = {c: quality[y == c, 0] for c in conds}
    out["signal_quality"] = {
        "per_condition_mean_EQ": {c: round(float(np.mean(v)), 1) for c, v in q.items()},
        "low_quality_recordings": {c: int(sum(r["low_quality"] for r in rows if r["condition"] == c)) for c in conds},
        "kruskal_p": float(f"{kruskal(*q.values()).pvalue:.3g}"),
    }

    # 2. Biomarkers across conditions
    bio = {}
    for key, col in [("TAR", "tar"), ("FAA", "faa"), ("EI", "ei"), ("stress_index", "stress_index")]:
        vals = {c: np.array([r[col] for r in rows if r["condition"] == c]) for c in conds}
        h = kruskal(*vals.values())
        n, k = len(rows), len(conds)
        bio[key] = {
            "median": {c: round(float(np.median(v)), 3) for c, v in vals.items()},
            "H": round(float(h.statistic), 2),
            "p": float(f"{h.pvalue:.3g}"),
            "epsilon_squared": round(float((h.statistic - k + 1) / (n - k)), 3),
        }
    out["biomarkers_kruskal_wallis"] = bio

    # 3. Heuristic stress index: stress tasks vs relaxing music
    idx = np.array([r["stress_index"] for r in rows])
    mask = np.isin(y, list(STRESS_TASKS | {"MUSIC"}))
    out["stress_index_auc_stress_tasks_vs_music"] = round(float(
        roc_auc_score(np.isin(y[mask], list(STRESS_TASKS)).astype(int), idx[mask])), 3)
    mask = np.isin(y, ["HORROR", "MUSIC"])
    out["stress_index_auc_horror_vs_music"] = round(float(
        roc_auc_score((y[mask] == "HORROR").astype(int), idx[mask])), 3)

    # 4. Five-class condition identification
    five = {}
    raw_knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
    five["v1-style: raw vectors, leave-one-recording-out"] = {
        "kNN on unscaled vectors": scores(y, cross_val_predict(raw_knn, X, y, LeaveOneOut()), len(conds))}
    for scheme, splitter, groups in [
        ("leave-one-recording-out", LeaveOneOut(), None),
        ("leave-one-recording-day-out", LeaveOneGroupOut(), days),
    ]:
        res = {name: scores(y, cross_val_predict(m, X, y, splitter, groups), len(conds))
               for name, m in models().items()}
        res["Quality only (EQ + clean-epoch ratio), random forest"] = scores(
            y, cross_val_predict(RandomForestClassifier(n_estimators=500, random_state=SEED),
                                 quality, y, splitter, groups), len(conds))
        five[scheme] = res
    out["five_class"] = five

    # Permutation test for the main model under the strict scheme
    score, _, pval = permutation_test_score(
        models()["NeuroRAG retrieval (kNN, k=5, cosine)"], X, y, groups=days,
        cv=LeaveOneGroupOut(), n_permutations=500, random_state=SEED, scoring="accuracy")
    out["neurorag_day_out_permutation"] = {"accuracy": round(float(score), 3),
                                           "p": round(float(pval), 4), "n_permutations": 500}

    # 5. Pairs recorded in the same period
    pairs = {}
    for a, b in [("HORROR", "MUSIC"), ("SCWT", "TMCT")]:
        m = np.isin(y, [a, b])
        res = {}
        for name, model in models().items():
            pred = cross_val_predict(model, X[m], y[m], LeaveOneGroupOut(), days[m])
            res[name] = scores(y[m], pred, 2)
        res["Quality only, random forest"] = scores(
            y[m], cross_val_predict(RandomForestClassifier(n_estimators=500, random_state=SEED),
                                    quality[m], y[m], LeaveOneGroupOut(), days[m]), 2)
        pairs[f"{a} vs {b}"] = res
    out["same_period_pairs_day_out"] = pairs

    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "evaluation.json").write_text(json.dumps(out, indent=2))
    (config.RESULTS_DIR / "RESULTS.md").write_text(to_markdown(out))
    print(to_markdown(out))


def to_markdown(o):
    L = ["# NeuroRAG v2 — Evaluation Results", "",
         f"{o['n_recordings']} recordings, {o['n_recording_days']} recording days. "
         "Generated by `scripts/evaluate.py`.", ""]
    sq = o["signal_quality"]
    L += ["## 1. Signal quality by condition", "",
          "| Condition | Mean EEG quality (0–100) | Low-quality recordings |", "|---|---|---|"]
    L += [f"| {c} | {sq['per_condition_mean_EQ'][c]} | {sq['low_quality_recordings'][c]} |"
          for c in sq["per_condition_mean_EQ"]]
    L += ["", f"Kruskal-Wallis across conditions: p = {sq['kruskal_p']}", ""]
    L += ["## 2. Biomarkers by condition (medians, Kruskal-Wallis)", "",
          "| Biomarker | " + " | ".join(o["biomarkers_kruskal_wallis"]["TAR"]["median"]) + " | H | p | ε² |",
          "|---|" + "---|" * (len(o["biomarkers_kruskal_wallis"]["TAR"]["median"]) + 3)]
    for k, v in o["biomarkers_kruskal_wallis"].items():
        L.append(f"| {k} | " + " | ".join(str(x) for x in v["median"].values())
                 + f" | {v['H']} | {v['p']} | {v['epsilon_squared']} |")
    L += ["", "## 3. Heuristic stress index", "",
          f"- AUC, stress tasks (CMPS/SCWT/TMCT) vs relaxing music: **{o['stress_index_auc_stress_tasks_vs_music']}**",
          f"- AUC, horror video vs relaxing music: **{o['stress_index_auc_horror_vs_music']}**",
          "- 0.5 = no better than chance.", ""]

    def table(res):
        rows = ["| Model | Accuracy | Balanced acc. | Macro F1 | Correct | Chance | p (vs chance) |",
                "|---|---|---|---|---|---|---|"]
        for name, s in res.items():
            rows.append(f"| {name} | {s['accuracy']} | {s['balanced_accuracy']} | {s['macro_f1']} | "
                        f"{s['correct']}/{s['n']} | {s['chance']} | {s['p_vs_chance']} |")
        return rows

    L += ["## 4. Five-class condition identification", ""]
    for scheme, res in o["five_class"].items():
        L += [f"### {scheme}", ""] + table(res) + [""]
    p = o["neurorag_day_out_permutation"]
    L += [f"Permutation test (NeuroRAG retrieval, day-out, {p['n_permutations']} permutations): "
          f"accuracy {p['accuracy']}, p = {p['p']}", ""]
    L += ["## 5. Same-period pairs (leave-one-recording-day-out)", ""]
    for pair, res in o["same_period_pairs_day_out"].items():
        L += [f"### {pair}", ""] + table(res) + [""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
