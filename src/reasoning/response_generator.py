import json
from pathlib import Path
from tqdm import tqdm

from src.models.llm import load_mistral_model

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


# ----------------------------
# Prompt formatting
# ----------------------------
def format_prompt(dialogue: str, hints: list[str]) -> str:
    hint_block = "\n".join(f"- {h}" for h in hints)

    with open(_PROMPTS_DIR / "generate_few_shots.txt", "r", encoding="utf-8") as f:
        examples = f.read()

    prompt = f"""You are a friendly and engaging conversation partner.
Given a dialogue and several hints (derived from commonsense inferences),
produce ONE natural, supportive, and contextually relevant response.

Guidelines:
- Use the hints naturally to guide your response (don't repeat them verbatim).
- Acknowledge the other person's feelings or situation.
- Keep it 1-3 sentences.
- Try to keep the conversation going with a follow-up question or suggestion when appropriate.

Here are some examples of good responses:
{examples}

Now for the new case:

Dialogue:
{dialogue}

Hints:
{hint_block}

Response:
"""
    return prompt


# ----------------------------
# Extract hint phrases from selected edges
# ----------------------------
def edge_to_hint(edge: str) -> str:
    # Example: financial_support ─[/r/HasProperty]→ supportive
    if "─[" not in edge or "]→" not in edge:
        return None
    src, rest = edge.split("─[", 1)
    rel, tgt = rest.split("]→")
    src, rel, tgt = src.strip(), rel.strip("/r/ "), tgt.strip()

    if rel == "HasProperty":
        return f"{src.replace('_', ' ').capitalize()} shows you're {tgt.replace('_', ' ')}."
    elif rel == "Desires":
        return f"{src.replace('_', ' ').capitalize()} often comes from a desire to {tgt.replace('_', ' ')}."
    elif rel == "HasReaction":
        return f"{src.replace('_', ' ').capitalize()} often makes people feel {tgt.replace('_', ' ')}."
    elif rel == "LeadsTo":
        return f"{src.replace('_', ' ').capitalize()} can lead to {tgt.replace('_', ' ')}."
    elif rel == "RelatedTo":
        return f"{src.replace('_', ' ').capitalize()} is closely related to {tgt.replace('_', ' ')}."
    elif rel == "Causes":
        return f"{src.replace('_', ' ').capitalize()} can cause {tgt.replace('_', ' ')}."
    elif rel == "HasEffect":
        return f"{src.replace('_', ' ').capitalize()} can result in {tgt.replace('_', ' ')}."
    else:
        return None

# ----------------------------
# Step 6 main pipeline
# ----------------------------
def generate_response(input_dir, output_dir, model_kwargs: dict | None = None):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    kwargs = model_kwargs or {"max_new_tokens": 256, "temperature": 0.7}
    pipe = load_mistral_model(**kwargs)
    files = sorted(input_dir.glob("*.json"))
    print(f"Running step6 on {len(files)} samples...")

    for file in tqdm(files):
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        dialogue = data["dialogue_context"]
        edge_list = data["selected_inference_edges"]

        hints = list(filter(None, [edge_to_hint(e) for e in edge_list]))
        prompt = format_prompt(dialogue, hints)

        response = pipe(prompt)[0]["generated_text"]
        response = response.split("Response:")[-1].strip()

        out = {
            "dialogue_context": dialogue,
            "central_words": data.get("central_words", []),
            "selected_inference_edges": edge_list,
            "hints": hints,
            "response": response
        }

        with open(output_dir / file.name, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"Step 6 completed. Output saved to {output_dir}")


if __name__ == "__main__":
    generate_response(
        input_dir="outputs/intermediate/step5",
        output_dir="outputs/intermediate/step6",
    )
