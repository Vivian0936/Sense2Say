from __future__ import annotations

import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"

_RELATION_TEMPLATES = {
    "/r/HasProperty":     "{src} has the property of being {tgt}",
    "/r/Desires":         "{src} often involves a desire to {tgt}",
    "/r/HasReaction":     "{src} often makes people feel {tgt}",
    "/r/LeadsTo":         "{src} can lead to {tgt}",
    "/r/HasPrerequisite": "{src} requires {tgt} first",
    "/r/Causes":          "{src} can cause {tgt}",
    "/r/UsedFor":         "{src} is used for {tgt}",
    "/r/IsA":             "{src} is a type of {tgt}",
    "/r/CapableOf":       "{src} is capable of {tgt}",
    "/r/AtLocation":      "{src} is typically found at {tgt}",
    "/r/PartOf":          "{src} is part of {tgt}",
    "/r/RelatedTo":       "{src} is closely related to {tgt}",
}


def _fact_to_hint(fact: str) -> str | None:
    """Convert a raw triple string to a natural-language hint."""
    m = re.match(r"(.+?) ─\[(.+?)\]→ (.+)", fact)
    if not m:
        return None
    src = m.group(1).replace("_", " ").strip()
    rel = m.group(2).strip()
    tgt = m.group(3).replace("_", " ").strip()
    template = _RELATION_TEMPLATES.get(rel, "{src} is related to {tgt}")
    return template.format(src=src, tgt=tgt).capitalize()


def _format_prompt(
    dialogue: str,
    facts: list[str],
    conclusion: str | None = None,
    queries: dict | None = None,
    topics: dict | None = None,
) -> str:
    with open(_PROMPTS_DIR / "response_generation.txt", "r", encoding="utf-8") as f:
        examples = f.read()

    # Conclusion is a hard constraint — phrase it as a direct instruction
    conclusion_section = (
        f"REQUIRED: Your response MUST agree with this conclusion — do not contradict it:\n"
        f">> {conclusion}\n\n"
    ) if conclusion else ""

    # Build context section from upstream analysis (Steps 1 & 2)
    context_lines = []
    if queries:
        explicit = queries.get("explicit_queries", [])
        implicit = queries.get("implicit_queries", [])
        if explicit:
            context_lines.append("Topics in focus: " + ", ".join(explicit))
        if implicit:
            context_lines.append("Background to consider: " + ", ".join(implicit))
    if topics:
        extend = topics.get("extend_topics", [])
        if extend:
            context_lines.append("Directions to explore: " + ", ".join(extend))
    context_section = ("Context:\n" + "\n".join(f"- {l}" for l in context_lines) + "\n\n") if context_lines else ""

    if facts:
        hints = [h for h in (_fact_to_hint(f) for f in facts) if h]
        hints_section = "Hints:\n" + "\n".join(f"- {h}" for h in hints) + "\n\n"
    else:
        hints_section = ""

    return f"""You are a friendly conversation partner. Given a dialogue and a conclusion, write ONE natural response (1-2 sentences) that delivers the conclusion while keeping the conversation flowing. Acknowledge the speaker's situation and stay on topic.

{examples}
Dialogue: {dialogue}
Conclusion: {conclusion if conclusion else "Use the hints and context to form a helpful response."}
{hints_section}Response:"""


def generate_response_single(
    dialogue: str,
    facts: list[str],
    pipe,
    model_kwargs: dict,
    conclusion: str | None = None,
    queries: dict | None = None,
    topics: dict | None = None,
) -> str:
    """
    LLM Call 6: Generate a single response given a dialogue, selected facts (K^S),
    a pre-derived reasoning conclusion, and upstream analysis from Steps 1 & 2.
    """
    prompt = _format_prompt(dialogue, facts, conclusion=conclusion, queries=queries, topics=topics)
    temperature = model_kwargs.get("temperature", 0.7)
    resp = pipe(
        prompt,
        truncation=True,
        return_full_text=False,
        max_new_tokens=model_kwargs.get("max_new_tokens", 128),
        temperature=temperature,
        do_sample=temperature > 0,
    )[0]["generated_text"]

    # Strip any leading "Response:" prefix the model may echo
    if "Response:" in resp:
        resp = resp.split("Response:")[-1]

    # Truncate at any stop marker to prevent the model from generating fake follow-up dialogue
    for stop_marker in ["###", "---", "=== New", "\n\n"]:
        if stop_marker in resp:
            resp = resp.split(stop_marker)[0]

    # Keep only the first sentence
    for punct in [".", "!", "?"]:
        idx = resp.find(punct)
        if idx != -1:
            resp = resp[:idx + 1]
            break

    return resp.strip()
