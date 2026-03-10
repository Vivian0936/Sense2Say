from __future__ import annotations

import json
import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


def _format_prompt(dialogue: str) -> str:
    with open(_PROMPTS_DIR / "topic_planning.txt", "r", encoding="utf-8") as f:
        examples = f.read()

    return f"""You are a dialogue topic planning assistant.

Given a dialogue, plan the topics for an ideal response.

Output a JSON object with:
- "maintain_topics": topics the response should continue from the current dialogue (list of strings)
- "extend_topics": related topics that could naturally enrich or advance the conversation (list of strings)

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
                "maintain_topics": list(result.get("maintain_topics", [])),
                "extend_topics": list(result.get("extend_topics", [])),
            }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: return empty lists
    return {
        "maintain_topics": [],
        "extend_topics": [],
    }


def plan_topics(dialogue: str, pipe, model_kwargs: dict) -> dict:
    """
    LLM Call 2: Topic Planning.

    Returns a dict with maintain_topics and extend_topics (both lists of strings).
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
