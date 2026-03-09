import json
from pathlib import Path

import yaml
from tqdm import tqdm

from src.models.llm import load_mistral_model

ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "configs" / "pipeline_config.yaml"
INPUT_PATH = ROOT_DIR / "data" / "dialogues.json"
OUTPUT_PATH = ROOT_DIR / "evaluation" / "results" / "baseline.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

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
    inp = INPUT_PATH
    outp = OUTPUT_PATH
    outp.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    model_kwargs = dict(cfg.get("baseline_generation", {}))

    with open(inp, "r", encoding="utf-8") as f:
        items = json.load(f)

    pipe = load_mistral_model(**model_kwargs)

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
