import json
import os
import time
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

model = "deepseek-v3"
temperature = 0.0

BASELINE_PATH  = "evaluation/results/baseline.json"
RESPONSE_PATH  = "outputs/intermediate/step6/response.json"
DIALOGUE_PATH  = "outputs/intermediate/step6/dialogue.json"
OUTPUT_PATH    = "evaluation/results/A_baseline_B_Mine.json"

with open(BASELINE_PATH, "r", encoding="utf-8") as f:
    baseline_data = json.load(f)
    data_A = [item["response"] for item in baseline_data]

with open(RESPONSE_PATH, "r", encoding="utf-8") as f:
    data_B = json.load(f)

with open(DIALOGUE_PATH, "r", encoding="utf-8") as f:
    dialogue = json.load(f)

assert len(data_A) == len(data_B) == len(dialogue), \
    f"Length mismatch: baseline={len(data_A)}, system={len(data_B)}, dialogue={len(dialogue)}"

results = []

for i in range(len(data_B)):
    context = dialogue[i]
    response_A = data_A[i]
    response_B = data_B[i]

    prompt = f"""You are a dialogue evaluation expert. Your task is to compare two responses (A and B) to the same dialogue context.

Please assess which response is better on the following four aspects:
1. Naturalness - How fluent and human-like the response is.
2. Engagingness - How engaging or interesting the response is.
3. Specificity - How specific and contextually appropriate the response is.
4. Overall Quality - Which response overall feels better in the conversation.

Then, for each aspect, choose the better response (A or B) and explain your reasoning briefly.

# Dialogue Context:
{context}

# Response A:
{response_A}

# Response B:
{response_B}

Please write your output in the following JSON format:
{{
  "naturalness": {{"preferred": "A", "explanation": "..." }},
  "engagingness": {{"preferred": "B", "explanation": "..." }},
  "specificity": {{"preferred": "A", "explanation": "..." }},
  "overall": {{"preferred": "A", "explanation": "..." }}
}}"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )

        result_text = response.choices[0].message.content.strip()

        if result_text.startswith("```json"):
            result_text = result_text[len("```json"):].strip()
        if result_text.endswith("```"):
            result_text = result_text[:-len("```")].strip()

        result_json = json.loads(result_text)
        result_json["id"] = i + 1
        results.append(result_json)

        print(f"[{i+1}/{len(data_B)}] done")
        time.sleep(0.5)

    except Exception as e:
        print(f"Error with item {i+1}: {e}")
        continue

os.makedirs("evaluation/results", exist_ok=True)
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"Done. Saved {len(results)} results to {OUTPUT_PATH}")
