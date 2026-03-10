from __future__ import annotations

import json
import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"

_VALID_SUBTYPES = {"physical", "social", "causal", "temporal", "spatial"}
_DEFAULT_SUBTYPES = ["physical", "social"]


def _format_prompt(
    explicit_queries: list,
    implicit_queries: list,
    maintain_topics: list,
    extend_topics: list,
) -> str:
    with open(_PROMPTS_DIR / "knowledge_routing.txt", "r", encoding="utf-8") as f:
        examples = f.read()

    return f"""You are a knowledge routing assistant.

Given the queries and topics from a dialogue, select which knowledge subtypes are needed.

Available subtypes:
- physical: physical properties, uses, composition of objects (ConceptNet: usedFor, madeOf, hasProperty)
- social: interpersonal intentions, reactions, needs (ATOMIC: xIntent, xReact, xNeed)
- causal: causes, reasons, effects (ATOMIC: causes, xReason)
- temporal: sequences, prerequisites, timelines (ConceptNet + Wikidata)
- spatial: spatial relationships between objects (VisualGenome: on, near, inside)

Output a JSON object with:
- "subtypes": list of required subtype strings (subset of: physical, social, causal, temporal, spatial)

Output STRICT JSON ONLY. No explanation outside the JSON.

{examples}

=== New Case ===
explicit_queries: {json.dumps(explicit_queries)}
implicit_queries: {json.dumps(implicit_queries)}
maintain_topics: {json.dumps(maintain_topics)}
extend_topics: {json.dumps(extend_topics)}

Output:"""


def _parse_output(text: str) -> list:
    # Try to find a JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            subtypes = result.get("subtypes", [])
            # Filter to valid subtypes only
            valid = [s for s in subtypes if s in _VALID_SUBTYPES]
            if valid:
                return valid
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Try to find a JSON array directly
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            subtypes = json.loads(match.group())
            valid = [s for s in subtypes if s in _VALID_SUBTYPES]
            if valid:
                return valid
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: return default subtypes
    return list(_DEFAULT_SUBTYPES)


def route_knowledge(
    explicit_queries: list,
    implicit_queries: list,
    maintain_topics: list,
    extend_topics: list,
    pipe,
    model_kwargs: dict,
) -> list:
    """
    LLM Call 3: Knowledge Router.

    Returns a list of subtype strings from: physical, social, causal, temporal, spatial.
    Falls back to ["physical", "social"] if parsing fails.
    """
    prompt = _format_prompt(explicit_queries, implicit_queries, maintain_topics, extend_topics)
    temperature = model_kwargs.get("temperature", 0.1)
    resp = pipe(
        prompt,
        truncation=True,
        return_full_text=False,
        max_new_tokens=model_kwargs.get("max_new_tokens", 128),
        temperature=temperature,
        do_sample=temperature > 0,
    )[0]["generated_text"]
    return _parse_output(resp)
