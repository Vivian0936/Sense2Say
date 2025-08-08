
import openai
import json
import time

client = openai.OpenAI(api_key="")

model = "gpt-4o"
temperature = 0.0

with open("/people/yixing/Sense2Say/intermedia_data/response_comparison/baseline.json", "r", encoding="utf-8") as f:
    data_A = json.load(f)

with open("/people/yixing/Sense2Say/intermedia_data/response_comparison/response_gen_backup.json", "r", encoding="utf-8") as f:
    data_B = json.load(f)

with open("/people/yixing/Sense2Say/intermedia_data/step6_outputs/dialogue.json", "r", encoding="utf-8") as f:
    dialogue = json.load(f)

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
            temperature=temperature
        )

        result_text = response.choices[0].message.content.strip()

        if result_text.startswith("```json"):
            result_text = result_text[len("```json"):].strip()
        if result_text.endswith("```"):
            result_text = result_text[:-len("```")].strip()

        print("Cleaned GPT Output:\n", result_text)

        result_json = json.loads(result_text)
        result_json["id"] = i + 1
        results.append(result_json)

        print(f"Finished item {i+1}")
        time.sleep(1.5)

    except Exception as e:
        print(f"Error with item {i+1}: {e}")
        continue

# 保存结果
with open("A_baseline_B_Convo.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("Done.")