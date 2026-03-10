from __future__ import annotations

import json
import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


def _format_prompt(dialogue: str) -> str:
    with open(_PROMPTS_DIR / "demand_analysis.txt", "r", encoding="utf-8") as f:
        examples = f.read()

    return f"""You are a dialogue analysis assistant.

Given a dialogue, analyze it and output a JSON object with these fields:
- "explicit_queries": concepts/topics directly mentioned in the dialogue
- "implicit_queries": unstated knowledge that would help understand or respond to the dialogue
- "maintain_topics": topics the response should continue
- "extend_topics": related topics that could naturally enrich the response
- "knowledge_gap_score": float 0.0-1.0
  (0.0 = LLM already has full context, e.g. simple greetings;
   1.0 = specialized procedural or factual knowledge clearly needed)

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
                "explicit_queries":  list(result.get("explicit_queries", [])),
                "implicit_queries":  list(result.get("implicit_queries", [])),
                "maintain_topics":   list(result.get("maintain_topics", [])),
                "extend_topics":     list(result.get("extend_topics", [])),
                "knowledge_gap_score": float(result.get("knowledge_gap_score", 0.5)),
            }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: treat as uncertain, let retrieval proceed
    return {
        "explicit_queries": [],
        "implicit_queries": [],
        "maintain_topics": [],
        "extend_topics": [],
        "knowledge_gap_score": 0.5,
    }


def analyze_demands(dialogue: str, pipe, model_kwargs: dict) -> dict:
    """
    Step 1: Demand Analysis.

    Returns a dict with explicit_queries, implicit_queries, maintain_topics,
    extend_topics, and knowledge_gap_score.
    """
    prompt = _format_prompt(dialogue)
    temperature = model_kwargs.get("temperature", 0.3)
    resp = pipe(
        prompt,
        truncation=True,
        return_full_text=False,
        max_new_tokens=model_kwargs.get("max_new_tokens", 512),
        temperature=temperature,
        do_sample=temperature > 0,
    )[0]["generated_text"]
    return _parse_output(resp)
