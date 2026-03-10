from __future__ import annotations

import json
import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


def _format_prompt(dialogue: str, facts: list) -> str:
    with open(_PROMPTS_DIR / "fact_evaluation.txt", "r", encoding="utf-8") as f:
        examples = f.read()

    facts_block = "\n".join(f"- {e}" for e in facts) if facts else "(none)"

    return f"""You are a knowledge evaluation assistant.

Given a dialogue and retrieved commonsense facts, select which facts are useful
for generating a better, more informed response.

Output a JSON object with:
- "selected_facts": list of fact strings that are directly relevant (subset of the facts provided below)
- "is_sufficient": true if selected_facts provides enough knowledge to enrich the response
- "refined_queries": better search terms to try next if is_sufficient is false (empty list if sufficient)

IMPORTANT: selected_facts must only contain strings that appear EXACTLY in the Retrieved Facts below.
Output STRICT JSON ONLY.

{examples}

=== New Case ===

Dialogue:
{dialogue}

Retrieved Facts:
{facts_block}

Output:"""


def _parse_output(text: str, all_facts: list) -> dict:
    all_facts_set = set(all_facts)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            # Hallucination guard: only keep facts that were actually retrieved
            raw_selected = result.get("selected_facts", [])
            selected = [f for f in raw_selected if f in all_facts_set]
            is_sufficient = bool(result.get("is_sufficient", bool(selected)))
            refined = list(result.get("refined_queries", []))
            return {
                "selected_facts": selected,
                "is_sufficient": is_sufficient,
                "refined_queries": refined,
            }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: use top facts directly
    fallback = all_facts[:3]
    return {
        "selected_facts": fallback,
        "is_sufficient": bool(fallback),
        "refined_queries": [],
    }


def evaluate_facts(
    dialogue: str,
    facts: list,
    pipe,
    model_kwargs: dict,
) -> dict:
    """
    LLM Call 4: Fact Filtering.

    Given a dialogue and a flat list of retrieved facts from multiple sources,
    selects the most relevant subset (K^S), reports whether facts are sufficient,
    and suggests refined queries if not.

    Args:
        dialogue: the dialogue string
        facts: flat list of retrieved fact strings from all knowledge sources
        pipe: HuggingFace pipeline
        model_kwargs: dict with max_new_tokens, temperature, etc.

    Returns:
        dict with selected_facts, is_sufficient, refined_queries
    """
    prompt = _format_prompt(dialogue, facts)
    temperature = model_kwargs.get("temperature", 0.3)
    resp = pipe(
        prompt,
        truncation=True,
        return_full_text=False,
        max_new_tokens=model_kwargs.get("max_new_tokens", 512),
        temperature=temperature,
        do_sample=temperature > 0,
    )[0]["generated_text"]
    return _parse_output(resp, facts)
