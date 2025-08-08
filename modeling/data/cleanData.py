import json

with open("reflect_shuffled_predictedcs_0_100_predicteddiv5.json", "r", encoding="utf-8") as f:
    data = json.load(f)

cleaned_data = []
for dialogue in data:
    new_dialogue = {
        "dialogue_id": dialogue.get("dialogue_id"),
        "turns": []
    }
    for turn in dialogue.get("turns", []):
        new_turn = {
            "uid": turn.get("uid"),
            "sid": turn.get("sid"),
            "utt": turn.get("utt")
        }
        new_dialogue["turns"].append(new_turn)
    cleaned_data.append(new_dialogue)

with open("simplified_dialogues.json", "w", encoding="utf-8") as f:
    json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
