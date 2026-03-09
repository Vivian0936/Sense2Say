import json
from pathlib import Path

STEP6_DIR = Path(__file__).parent.parent / "outputs" / "intermediate" / "step6"

response = []
dialogue = []

for i in range(1, 101):
    with open(STEP6_DIR / f"{i}.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        response.append(data["response"])
        dialogue.append(data["dialogue_context"])

with open(STEP6_DIR / "response.json", "w", encoding="utf-8") as f:
    json.dump(response, f, indent=2, ensure_ascii=False)

with open(STEP6_DIR / "dialogue.json", "w", encoding="utf-8") as f:
    json.dump(dialogue, f, indent=2, ensure_ascii=False)

print(f"Saved {len(response)} responses to {STEP6_DIR / 'response.json'}")
