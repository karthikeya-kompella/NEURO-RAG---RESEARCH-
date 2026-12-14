# 🧠 NeuroRAG — Explainable EEG Stress Analysis via Retrieval-Augmented Generation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20677189.svg)](https://doi.org/10.5281/zenodo.20677189)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Turns EEG recordings into interpretable biomarkers and a plain-language
summary, retrieves the most similar past recordings, and asks an LLM to explain
the subject's likely cognitive/affective state with evidence.

> **v2 (this version)** fixes several bugs in the original pipeline and replaces
> its evaluation with a leakage-safe one. The results below **supersede** the
> numbers in the v1 Zenodo preprint — see [What changed in v2](#what-changed-in-v2).

---

## What is NeuroRAG?

Most EEG stress detectors output a single label:

```
Brain signals → model → "Stressed"
```

NeuroRAG aims to output an explanation:

```
EEG → clean epochs → biomarkers → text summary ─┬─► LLM explanation with evidence
                                                └─► top-5 similar past recordings
```

## Dataset

112 recordings from an Emotiv Insight headset (AF3, T7, Pz, T8, AF4 at 128 Hz),
included in this repository, across five conditions:

| Condition | Folder | Recordings | Recorded |
|---|---|---|---|
| CMPS — complex maths problems | `Complex Mathematical Problem solving (CMPS)/` | 22 | Sep–Oct 2022 |
| HORROR — horror video | `Horrer Video Stimulation/` | 22 | Jun 2022 |
| MUSIC — relaxing music | `Participants Listening to Relaxing Music/` | 20 | Jun 2022 |
| SCWT — Stroop colour-word test | `Stroop Colour Word Test(SCWT)/` | 24 | Nov 2022 |
| TMCT — Trier mental challenge | `Trier Mental Challenge Test (TMCT)/` | 24 | Nov 2022 |

Participant IDs are not available, so recordings are grouped by **recording
day** (19 days) for cross-validation. Conditions were recorded in different
periods and with different signal quality, which matters for evaluation (below).

## Pipeline (v2)

1. **Load and filter** — 0.5–45 Hz band-pass, 50 Hz notch, values in µV
2. **Epoch and clean** — 4 s epochs; reject epochs with headset EEG quality < 50 % or
   peak-to-peak > 500 µV; recordings with < 5 clean epochs are flagged low-quality
3. **Band powers** — Welch PSD per epoch, median over clean epochs, in µV²
4. **Biomarkers**
   - TAR = θ / α (fatigue, workload)
   - FAA = ln α(AF4) − ln α(AF3); **positive = relatively more left-frontal activity
     (approach), negative = more right-frontal activity (withdrawal)**
   - EI = β / (α + θ) (engagement)
   - a heuristic stress index (kept for continuity, **not a validated measure and never used as a label**)
5. **35-dimensional feature vector** — log band powers, per-channel relative α/β/θ,
   per-channel β/α, TAR, FAA, EI, stress index, log α per channel, frontal β asymmetry
6. **Case base** — SQLite, one row per recording (rebuilds never duplicate)
7. **Retrieval** — z-scored features, cosine similarity, top-5, query excluded
8. **LLM explanation** — OpenRouter; output checked for **faithfulness** (are the
   quoted biomarker values the real ones?)

## Results (v2)

Full tables: [`results/RESULTS.md`](results/RESULTS.md). Reproduce with
`python scripts/build_db.py && python scripts/evaluate.py`.

### Five-class condition identification

| Evaluation | NeuroRAG retrieval | Best baseline | Quality-only baseline | Chance |
|---|---|---|---|---|
| v1-style (raw vectors, leave-one-recording-out) | 21.4 % | — | — | 20 % |
| Leave-one-recording-out | 28.6 % | 33.9 % (logistic regression) | **33.9 %** | 20 % |
| **Leave-one-recording-day-out** | 17.0 % (permutation p = 0.92) | 25.0 % (random forest, p = 0.12) | 23.2 % | 20 % |

### Same-period pairs (recorded on the same days, day-out CV)

| Pair | NeuroRAG retrieval | Best baseline | Quality-only | Chance |
|---|---|---|---|---|
| SCWT vs TMCT | **64.6 %** (p = 0.03) | **70.8 %** logistic regression (p = 0.003) | 62.5 % (p = 0.06) | 50 % |
| HORROR vs MUSIC | 54.8 % (p = 0.32) | 54.8 % | 52.4 % | 50 % |

### Biomarkers across conditions (Kruskal-Wallis)

| Biomarker | p | Effect (ε²) |
|---|---|---|
| TAR | **0.012** | 0.08 (highest in CMPS, lowest in MUSIC) |
| FAA | 0.60 | ≈ 0 |
| EI | 0.34 | ≈ 0 |
| Heuristic stress index | 0.23 | ≈ 0 |

The heuristic stress index separates stress tasks from relaxing music only
weakly (AUC 0.63) and horror from music hardly at all (AUC 0.57).

### What the results say

- **Recording-level features do not identify the condition once recordings from
  the same day are kept out of training.** The earlier positive impression came
  from evaluation leakage (see below).
- **Signal quality alone predicts condition about as well as the EEG features** in
  the lenient setting — quality differs by recording period (mean EEG quality
  45 % for CMPS vs 75 % for HORROR), so condition is confounded with recording
  conditions.
- **The one robust signal:** Stroop vs Trier, recorded on the same days, are
  separable at 65–71 % (p < 0.05), beyond what signal quality alone explains.
- The v1 claim that horror video is distinguishable from cognitive stress via
  frontal asymmetry is **not supported**: FAA does not differ between conditions,
  and HORROR vs MUSIC is at chance.
- The LLM component is not yet evaluated; `scripts/evaluate_llm.py` compares RAG vs
  no-RAG on condition accuracy and faithfulness once an API key is set.

## What changed in v2

| v1 issue | Effect | v2 fix |
|---|---|---|
| Main loop re-run → **336 DB rows for 112 recordings** | Recordings retrieved their own duplicates | `file_path UNIQUE` + upsert |
| Query file included in its own search (similarity 1.000) | Inflated "Table 1" | Query always excluded |
| `subject_id` taken from the file prefix, which encodes the **condition**, not the person | No real subject grouping | Group by recording day |
| `abs(FAA)` in the stress score | Left-frontal (approach) asymmetry counted as stress | Only right-frontal asymmetry counts |
| Narrative read FAA > 0 as "stress/withdrawal" | Direction reversed (FAA > 0 = left activation = approach) | Corrected interpretation |
| Band powers in V² | Narrative printed `0.0000` for every band | µV² |
| Docstring promised 35 dims, code produced 30 | Paper/code mismatch | Real 35-dim vector |
| Raw (unscaled) cosine similarity | TAR dominated, absolute powers ignored | z-scored features |
| Rule-based stress label treated as ground truth | Circular results | Task condition is the label; index is descriptive only |
| No artefact handling | Very noisy recordings (median peak-to-peak > 1 mV in some files) | Quality + amplitude epoch rejection |
| Hard-coded `C:\Users\...` paths, API key in notebook | Not reproducible | Relative paths, env vars, `requirements.txt`, tests |

The original notebooks are kept in [`notebooks/v1/`](notebooks/v1) for reference.

## Limitations and next steps

- **No participant IDs** — true leave-one-subject-out is not possible; day-level grouping is a proxy.
- **Confounds** — condition is tied to recording period and signal quality; future
  data should interleave conditions within sessions.
- **Whole-recording features** discard temporal dynamics; epoch-level or
  sequence models may do better.
- **LLM explanations** need evaluation: faithfulness (script provided), RAG vs
  no-RAG, and expert rating.
- **Heuristic stress index** needs validation against self-reports or physiological measures.

## Getting Started

```bash
git clone https://github.com/karthikeya-kompella/NEURO-RAG---RESEARCH-.git
cd NEURO-RAG---RESEARCH-
pip install -r requirements.txt

python scripts/build_db.py          # features + case base  (~5 s)
python scripts/evaluate.py          # results/RESULTS.md     (~2 min)
pytest -q                           # unit tests

export OPENROUTER_API_KEY=sk-or-...  # optional, for the LLM
python scripts/assess.py "Stroop Colour Word Test(SCWT)/2 (6).edf"
python scripts/evaluate_llm.py --limit 40
```

## Repository Structure

```
├── neurorag/            config, features, narrative, store, retrieval, llm
├── scripts/             build_db.py, evaluate.py, assess.py, evaluate_llm.py
├── tests/               unit tests (FAA sign, units, 35 dims, dedupe, leakage, faithfulness)
├── results/             RESULTS.md, evaluation.json
├── notebooks/v1/        original exploratory notebooks
└── <condition folders>/ EEG recordings (.edf)
```

## Citation

v1 preprint (results superseded by v2 in this repository):

```bibtex
@misc{kompella2026neurorag,
  title  = {NeuroRAG: An Explainable EEG-Based Stress Detection System
            Using Retrieval-Augmented Generation},
  author = {Kompella, Karthikeya},
  year   = {2026},
  doi    = {10.5281/zenodo.20677189},
  url    = {https://doi.org/10.5281/zenodo.20677189},
  note   = {Zenodo preprint}
}
```

## Author

**Karthikeya Kompella** — B.Tech CSE (Data Analytics), VIT-AP University ·
[GitHub](https://github.com/karthikeya-kompella) ·
[LinkedIn](https://www.linkedin.com/in/karthikeyakompella/)

## License

[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
