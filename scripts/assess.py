"""Explain one EEG recording with the LLM, using similar past recordings.

    export OPENROUTER_API_KEY=sk-or-...
    python scripts/assess.py "Stroop Colour Word Test(SCWT)/2 (6).edf"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neurorag import config, store  # noqa: E402
from neurorag.features import process  # noqa: E402
from neurorag.llm import build_prompt, call_llm, faithfulness  # noqa: E402
from neurorag.narrative import generate_narrative  # noqa: E402
from neurorag.retrieval import Retriever  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rel = sys.argv[1]
    path = config.DATASET_ROOT / rel
    cond = next((k for k, v in config.CONDITIONS.items() if rel.startswith(v)), "UNKNOWN")

    rec = process(str(path), cond)
    narrative = generate_narrative(rec, hide_condition=True)
    cases = store.load_all(store.connect())
    hits = Retriever(cases).search(rec.vector, k=5, exclude_path=rel)

    print(narrative, "\n\nRetrieved:")
    for sim, c in hits:
        print(f"  {sim:.3f}  {c['condition']:<7} {c['file_path']}")
    answer = call_llm(build_prompt(narrative, hits))
    print("\n" + answer)
    print("\nFaithfulness:", faithfulness(answer, rec.biomarkers))
