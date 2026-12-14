"""LLM assessment over the query narrative + retrieved cases, and a simple
faithfulness check: every biomarker value the answer quotes must match the
query's real values."""
import re

import requests

from . import config

NUMBER_AFTER = {
    "theta_alpha_ratio": r"(?:TAR|theta[/ -]alpha(?: ratio)?)\D{0,15}?(-?\d+\.\d+)",
    "frontal_alpha_asymmetry": r"(?:FAA|frontal alpha asymmetry)\D{0,15}?([+-]?\d+\.\d+)",
    "engagement_index": r"(?:EI|engagement index)\D{0,15}?(-?\d+\.\d+)",
}


def build_prompt(query_narrative: str, hits: list[tuple[float, dict]] | None) -> str:
    prompt = (
        "You are assisting a researcher who studies EEG markers of stress. Describe the "
        "likely cognitive/affective state of the NEW recording. Quote biomarker values "
        "exactly as given. This is research, not a diagnosis.\n\n"
        f"NEW RECORDING:\n{query_narrative}\n"
    )
    if hits:
        prompt += "\nMOST SIMILAR PAST RECORDINGS (with their known task condition):\n"
        for i, (sim, case) in enumerate(hits, 1):
            prompt += f"\n[Case {i} | similarity {sim:.3f} | condition {case['condition']}]\n{case['narrative']}\n"
    prompt += (
        "\nAnswer with:\n1. STATE\n2. EVIDENCE (biomarkers with values)\n"
        "3. MOST LIKELY TASK CONDITION and why\n4. CONFIDENCE (low/medium/high) and why"
    )
    return prompt


def call_llm(prompt: str, max_tokens: int = 600) -> str:
    if not config.OPENROUTER_API_KEY:
        raise RuntimeError("Set the OPENROUTER_API_KEY environment variable.")
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
                 "Content-Type": "application/json", "X-Title": "NeuroRAG"},
        json={"model": config.LLM_MODEL, "temperature": 0.2, "max_tokens": max_tokens,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=90,
    ).json()
    if "choices" not in resp:
        raise RuntimeError(f"LLM error: {resp}")
    return resp["choices"][0]["message"]["content"]


def faithfulness(answer: str, biomarkers: dict, tolerance: float = 0.02) -> dict:
    """Fraction of quoted biomarker values that match the true values.

    Returns {'quoted': n, 'correct': m, 'score': m / n or None, 'errors': [...]}.
    A value counts as correct if it is within `tolerance` (absolute) or 2 %.
    """
    quoted = correct = 0
    errors = []
    for key, pattern in NUMBER_AFTER.items():
        for match in re.finditer(pattern, answer, flags=re.IGNORECASE):
            value = float(match.group(1))
            truth = biomarkers[key]
            quoted += 1
            if abs(value - truth) <= max(tolerance, 0.02 * abs(truth)):
                correct += 1
            else:
                errors.append({"biomarker": key, "quoted": value, "true": round(truth, 4)})
    return {"quoted": quoted, "correct": correct,
            "score": (correct / quoted) if quoted else None, "errors": errors}
