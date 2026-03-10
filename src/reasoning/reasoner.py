from __future__ import annotations

import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


def _format_prompt(dialogue: str, facts: list[str]) -> str:
    with open(_PROMPTS_DIR / "reasoning.txt", "r", encoding="utf-8") as f:
        examples = f.read()

    facts_block = "\n".join(f"- {f}" for f in facts) if facts else "(none)"

    return f"""You are a commonsense reasoning assistant. Read the dialogue and facts below, then reason step by step.

Rules:
- Write 2-4 sentences of Reasoning using the facts as premises.
- Write exactly one Conclusion sentence that directly answers the speaker's question.
- Focus ONLY on the dialogue given. Do NOT invent a different scenario.
- If facts are unhelpful, reason from general commonsense about the dialogue.
- Do NOT hedge when one answer is clearly correct.

{examples}
---
[NEW TASK - reason about THIS dialogue only]
Dialogue:
{dialogue}

Facts:
{facts_block}

Reasoning:"""


def _parse_output(text: str) -> dict:
    # return_full_text=False means the text starts right after "Reasoning:" in the prompt.
    # Split on "Conclusion:" to separate the two parts.
    if "Conclusion:" in text:
        parts = text.split("Conclusion:", 1)
        reasoning = parts[0].strip()
        raw_conclusion = parts[1].strip()
    else:
        reasoning = text.strip()
        raw_conclusion = ""

    # Keep only the first sentence of the conclusion
    conclusion = ""
    for punct in [".", "!", "?"]:
        idx = raw_conclusion.find(punct)
        if idx != -1:
            conclusion = raw_conclusion[:idx + 1]
            break
    if not conclusion:
        conclusion = raw_conclusion

    return {"reasoning": reasoning, "conclusion": conclusion}


def derive_conclusion(
    dialogue: str,
    facts: list[str],
    pipe,
    model_kwargs: dict,
) -> dict:
    """
    LLM Call 5: Commonsense Reasoning.

    Given a dialogue and selected facts (K^S), derives a logical conclusion
    before response generation. This prevents the response generator from
    ignoring hard-constraint facts and defaulting to surface-level heuristics.

    Returns:
        dict with 'reasoning' (chain-of-thought) and 'conclusion' (1-sentence answer)
    """
    prompt = _format_prompt(dialogue, facts)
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
