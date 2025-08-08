import json
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

INPUT_PATH  = "/people/yixing/Sense2Say/intermedia_data/dialogues.json"
OUTPUT_PATH = "/people/yixing/Sense2Say/intermedia_data/baseline.json"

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

    # 按你要求：温度0.7 + 最多生成256 token
    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True,           # 配合 temperature
        return_full_text=False,
    )

def build_prompt(turns):
    lines = [f'{t.get("sid","S")}: {t.get("utt","")}' for t in turns]
    dialogue = "\n".join(lines)
    prompt = (
        "You are a helpful, natural conversational partner.\n"
        "Read the dialogue and write the next reply as S2. Keep it relevant and concise.\n\n"
        "=== Dialogue ===\n"
        f"{dialogue}\n\n"
        "=== Your reply (as S2) ===\n"
    )
    return prompt

def main():
    inp = Path(INPUT_PATH)
    outp = Path(OUTPUT_PATH)
    outp.parent.mkdir(parents=True, exist_ok=True)

    with open(inp, "r", encoding="utf-8") as f:
        items = json.load(f)  

    pipe = load_mistral_model()

    results = []
    for ex in tqdm(items, desc="Generating"):
        did   = ex.get("dialogue_id", "")
        turns = ex.get("turns", [])

        prompt = build_prompt(turns)
        gen = pipe(prompt)[0]["generated_text"].strip()

        results.append({"dialogue_id": did, "response": gen})

    with open(outp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(results)} responses to {outp}")

if __name__ == "__main__":
    main()
