# 🧠 NeuroRAG — Explainable EEG-Based Stress Detection via Retrieval-Augmented Generation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20677189.svg)](https://doi.org/10.5281/zenodo.20677189)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

A system that combines EEG biomarker embeddings, clinical narrative generation
and RAG-based LLM reasoning to explain **why** a person is stressed — not just
label them "stressed".

---

## What is NeuroRAG?

Most EEG stress detectors work like this:

```
Brain signals → AI model → "Stressed" ✓
```

One word. No explanation, no evidence, little clinical value.

NeuroRAG works like this:

```
Brain signals → Biomarkers → Clinical narrative → RAG retrieval → LLM assessment
                                                        ↑
                                          5 most similar historical EEG cases
```

A clinician gets why the person is stressed, which brain regions are involved,
how the recording compares with similar past cases, and what to do next.

## Key Results

112 EEG recordings across 5 conditions:

| Condition | n | Mean stress | Mean TAR | % HIGH_STRESS |
|---|---|---|---|---|
| SCWT (Stroop test) | 24 | 0.502 | 2.505 | 33.3% |
| CMPS (math problems) | 22 | 0.428 | 2.603 | 13.6% |
| TMCT (mental challenge) | 24 | 0.418 | 2.314 | 12.5% |
| MUSIC (relaxing music) | 20 | 0.332 | 1.800 | 10.0% |
| HORROR (horror video) | 22 | 0.302 | 1.411 | 9.1% |

**Retrieval accuracy:** 24.1% (27 / 112) against a 20% random baseline.

### Key finding

Horror-video stimulation produces mostly LOW_STRESS labels (9.1% HIGH_STRESS)
despite being emotionally intense. NeuroRAG separates **prefrontal cognitive
stress** (TAR, FAA) from **limbic emotional arousal** — a clinically important
distinction that black-box classifiers can't show.

## Architecture

```
EEG signals (AF3, T7, Pz, T8, AF4)
        │
        ▼
Preprocessing — MNE-Python, band-pass 0.5–45 Hz, 50 Hz notch
        │
        ▼
Biomarker extraction
  ├── TAR = theta / alpha ratio        (cognitive fatigue)
  ├── FAA = frontal alpha asymmetry    (withdrawal / anxiety)
  └── EI  = engagement index           (cognitive load)
        │
        ▼
Clinical narrative (rule-based templates)
  "High TAR (2.50) — cognitive fatigue. Right frontal alpha dominance — withdrawal motivation…"
        │
        ▼
35-dim biomarker embedding → SQLite
        │   (at inference)
        ▼
Cosine similarity → top-5 historical cases
        │
        ▼
LLM (via OpenRouter) → evidence-grounded clinical report
```

## Biomarker Embedding (35 dimensions)

| Dims | Feature | Meaning |
|---|---|---|
| 0–4 | Mean band powers (δ, θ, α, β, γ) | Global brain state |
| 5–24 | Per-channel relative powers | Spatial stress distribution |
| 25 | TAR | Cognitive fatigue |
| 26 | FAA | Emotional valence / withdrawal |
| 27 | EI | Active cognitive load |
| 28 | Stress score | Composite, 0–1 |
| 29–33 | Absolute alpha per channel | Frontal relaxation map |
| 34 | Frontal beta asymmetry | Hemispheric load imbalance |

## Tech Stack

| | |
|---|---|
| EEG processing | MNE-Python, SciPy, NumPy |
| Data | Pandas, SQLite |
| Retrieval | Cosine similarity over biomarker embeddings |
| LLM | OpenRouter API |
| Analysis | Matplotlib, Seaborn, Jupyter |

## Repository Structure

```
├── neurorag_READY.ipynb     main pipeline: preprocessing → biomarkers → RAG → LLM report
├── neurorag_EDA.ipynb       stress distributions, confusion matrix, summary
├── Stroop Colour Word Test(SCWT)/              EEG recordings (.edf)
├── Complex Mathematical Problem solving (CMPS)/
├── Trier Mental Challenge Test (TMCT)/
├── Participants Listening to Relaxing Music/
├── Horrer Video Stimulation/
└── README.md
```

## Getting Started

```bash
git clone https://github.com/karthikeya-kompella/NEURO-RAG---RESEARCH-.git
cd NEURO-RAG---RESEARCH-
pip install mne scipy numpy pandas matplotlib seaborn tqdm requests jupyter
```

In the first cells of `neurorag_READY.ipynb`:

1. set the dataset path to this repository's folder
2. set `OPENROUTER_API_KEY` to your key

Then run, in order:

1. `neurorag_READY.ipynb` — builds the case database and runs the RAG pipeline
2. `neurorag_EDA.ipynb` — produces the visualisations and the summary

## Citation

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
