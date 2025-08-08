import json
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# ----------------------------
# Load mistral model
# ----------------------------
def load_mistral_model():
    model_id = "mistralai/Mistral-7B-Instruct-v0.3"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
        pad_token_id=tokenizer.pad_token_id
    )

    return pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256, temperature=0.7)

# ----------------------------
# Prompt formatting
# ----------------------------
def format_prompt(dialogue: str, hints: list[str]) -> str:
    hint_block = "\n".join(f"- {h}" for h in hints)

    examples = """
### Example 1
Dialogue:
S2: Hi there. Are you okay? You look a bit hungry.
S1: Yeah, I am. I haven't had anything to eat in a while.

Hints:
- Hungry often comes from a desire to eat.
- Hungry can lead to eats dinner.
- Hungry can lead to is no longer hungry.

Good response:
You sound really hungry—let's get you something simple first. Maybe grab a quick dinner so you can feel better; How about eating kebab?

---

### Example 2
Dialogue:
S1: Just hanging out with friends and stuff. You know, the usual.
S2: Yeah, I know what you mean. So, what do you think of our new teacher?
S1: She's okay, I guess. She's a little strict, but she seems nice enough.

Hints:
- Teacher often comes from a desire to show respect.
- Teacher often makes people feel interested.
- Teacher often comes from a desire to be able to ask questions.

Good response:
Yeah, sometimes strict teachers can still be great if they're approachable. Maybe showing respect and asking a few questions will help you connect with her more—have you had a chance to talk to her outside of class yet?

---

### Example 3
Dialogue:
S1: I can't believe I burnt the meat. I was really looking forward to this meal.
S2: What happened?
S1: I don't know. I was cooking it and then all of a sudden it was burnt.

Hints:
- Meat often comes from a desire to eat.
- Meat often makes people feel guilty.

Good response:
Oh no, that's such a shame. Don't feel bad though—let's figure out what we can make instead.

---

### Example 4
Dialogue:
S1: Hey, Skye. I've been meaning to talk to you about something.
S2: Hey, what's up?
S1: I wanted to tell you that I've been elected to the city council.

Hints:
- City council often comes from a desire to be involved in the community.
- City council often makes people feel pleased.

Good response:
Congrats—that's huge! Getting involved in the community is exciting; what's the first issue you want to work on?

---

### Example 5
Dialogue:
S1: Hey there! Thanks for taking the time to talk with me. It's really nice out here, isn't it?
S2: Yeah, it is. I love coming to this lake to relax and clear my head. There's something about being surrounded by nature that just makes me feel at peace.
S1: I know what you mean. I came out here today specifically to try and de-stress a bit. Work has been hectic lately and I just needed a break.

Hints:
- Lake often comes from a desire to relax.
- Lake often makes people feel relaxed.
- Peace may require to feel relaxed first.

Good response:
The lake is perfect for unwinding—take a few slow breaths and enjoy the view. Want to take a short walk to clear your head?
"""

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
def generate_response(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = load_mistral_model()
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
        input_dir="Sense2Say/intermedia_data/step5_outputs",
        output_dir="Sense2Say/intermedia_data/step6_outputs"
    )
