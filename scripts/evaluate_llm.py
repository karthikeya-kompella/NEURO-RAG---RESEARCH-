"""Does retrieval actually help the LLM? Compares RAG vs no-RAG on every
recording, leaving out the query's whole recording day from the case base.

Measures
- condition accuracy: does the LLM name the right task condition?
- faithfulness: share of quoted biomarker values that match the real ones

    export OPENROUTER_API_KEY=sk-or-...
    python scripts/evaluate_llm.py --limit 40     # writes results/llm_evaluation.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neurorag import config, store  # noqa: E402
from neurorag.llm import build_prompt, call_llm, faithfulness  # noqa: E402
from neurorag.narrative import generate_narrative  # noqa: E402
from neurorag.features import Recording  # noqa: E402
from neurorag.retrieval import Retriever  # noqa: E402

CONDITION_RE = re.compile(r"\b(" + "|".join(config.CONDITIONS) + r")\b")


def guessed_condition(answer: str) -> str | None:
    section = answer.split("MOST LIKELY TASK CONDITION", 1)[-1]
    m = CONDITION_RE.search(section.upper())
    return m.group(1) if m else None


def main(limit: int | None):
    cases = store.load_all(store.connect())
    if limit:
        cases_eval = cases[:: max(1, len(cases) // limit)][:limit]
    else:
        cases_eval = cases
    results = []
    for q in cases_eval:
        pool = [c for c in cases if c["recording_day"] != q["recording_day"]]
        hits = Retriever(pool).search(q["vector"], k=5)
        # Rebuild the narrative with the condition hidden
        rec = Recording(path=q["file_path"], condition=q["condition"],
                        recording_day=q["recording_day"],
                        biomarkers={"theta_alpha_ratio": q["tar"], "frontal_alpha_asymmetry": q["faa"],
                                    "engagement_index": q["ei"], "stress_index": q["stress_index"]},
                        n_epochs=q["n_epochs"], n_good_epochs=q["n_good_epochs"],
                        low_quality=bool(q["low_quality"]))
        narrative = q["narrative"].replace(f"condition: {q['condition']}", "condition: UNKNOWN")
        truth = rec.biomarkers
        row = {"file": q["file_path"], "condition": q["condition"]}
        for mode, h in (("rag", hits), ("no_rag", None)):
            answer = call_llm(build_prompt(narrative, h))
            row[mode] = {"guess": guessed_condition(answer), "faithfulness": faithfulness(answer, truth)}
        results.append(row)
        print(row["file"], row["condition"], row["rag"]["guess"], row["no_rag"]["guess"])

    def summary(mode):
        acc = sum(r[mode]["guess"] == r["condition"] for r in results) / len(results)
        f = [r[mode]["faithfulness"]["score"] for r in results if r[mode]["faithfulness"]["score"] is not None]
        return {"condition_accuracy": round(acc, 3),
                "mean_faithfulness": round(sum(f) / len(f), 3) if f else None}

    out = {"n": len(results), "model": config.LLM_MODEL,
           "rag": summary("rag"), "no_rag": summary("no_rag"), "per_recording": results}
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "llm_evaluation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_recording"}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="evaluate a spread-out subset")
    main(ap.parse_args().limit)
