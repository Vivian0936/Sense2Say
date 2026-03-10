from __future__ import annotations

import json
import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


def _format_prompt(dialogue: str) -> str:
    with open(_PROMPTS_DIR / "query_analysis.txt", "r", encoding="utf-8") as f:
        examples = f.read()

    return f"""You are a dialogue analysis assistant.

Given a dialogue, identify the knowledge queries needed to generate an informed response.

Output a JSON object with:
- "explicit_queries": concepts and topics directly mentioned in the dialogue (list of strings)
- "implicit_queries": unstated background knowledge that would help understand or respond (list of strings)

Output STRICT JSON ONLY. No explanation outside the JSON.

{examples}

=== New Dialogue ===
{dialogue}

Output:"""


def _parse_output(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            return {
                "explicit_queries": list(result.get("explicit_queries", [])),
                "implicit_queries": list(result.get("implicit_queries", [])),
            }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: return empty lists
    return {
        "explicit_queries": [],
        "implicit_queries": [],
    }


def analyze_queries(dialogue: str, pipe, model_kwargs: dict) -> dict:
    """
    LLM Call 1: Query Analysis.

    Returns a dict with explicit_queries and implicit_queries (both lists of strings).
    """
    prompt = _format_prompt(dialogue)
    temperature = model_kwargs.get("temperature", 0.3)
    resp = pipe(
        prompt,
        truncation=True,
        return_full_text=False,
        max_new_tokens=model_kwargs.get("max_new_tokens", 256),
        temperature=temperature,
        do_sample=temperature > 0,
    )[0]["generated_text"]
    return _parse_output(resp)
