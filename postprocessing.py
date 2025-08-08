import json

response = []
dialogue = []

for i in range(1,101):
    with open(f"/people/yixing/Sense2Say/intermedia_data/step6_outputs/{i}.json", "r", encoding="utf-8") as f:    
        data = json.load(f)

        response.append(data["response"])
        dialogue.append(data["dialogue_context"])

with open("/people/yixing/Sense2Say/intermedia_data/step6_outputs/response.json", "w", encoding="utf-8") as f:
    json.dump(response, f, indent=2, ensure_ascii=False)

with open("/people/yixing/Sense2Say/intermedia_data/step6_outputs/dialogue.json", "w", encoding="utf-8") as f:
    json.dump(dialogue, f, indent=2, ensure_ascii=False)

print("Responses saved to /people/yixing/Sense2Say/intermedia_data/step6_outputs/response.json")