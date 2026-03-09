import json
import re
from pathlib import Path
from tqdm import tqdm

from steps.model_utils import load_mistral_model

# 65, 66, 74



# ----------------------------
# Prompt formatting (Example moved to END)
# ----------------------------
def format_prompt(dialogue: str, central_words: list[str], edges: list[str]) -> str:
    edge_block = "\n".join(f"- {e}" for e in edges)

    few_shots = """
### Example 1: hungry
Dialogue:
S2: Hi there. Are you okay? You look a bit hungry.
S1: Yeah, I am. I haven't had anything to eat in a while.

Central_words:
["hungry"]

Candidate commonsense graph:
- hungry ─[/r/HasReaction]→ content
- hungry ─[/r/HasReaction]→ happy
- hungry ─[/r/LeadsTo]→ is_satisfied
- hungry ─[/r/Desires]→ to_eat_something
- hungry ─[/r/HasProperty]→ kind
- hungry ─[/r/HasProperty]→ considerate
- hungry ─[/r/LeadsTo]→ eats_with_PersonY
- hungry ─[/r/HasProperty]→ kind
- hungry ─[/r/LeadsTo]→ eats_a_large_meal
- hungry ─[/r/Desires]→ to_gain_weight
- hungry ─[/r/HasReaction]→ full
- hungry ─[/r/Desires]→ to_avoid_getting_sick
- hungry ─[/r/LeadsTo]→ eats_dinner
- hungry ─[/r/HasPrerequisite]→ to_have_a_good_appetite
- hungry ─[/r/LeadsTo]→ is_no_longer_hungry
- hungry ─[/r/Desires]→ to_eat
- hungry ─[/r/HasReaction]→ bored
- hungry ─[/r/HasProperty]→ depressed
- hungry ─[/r/LeadsTo]→ loses_weight
- hungry ─[/r/Desires]→ to_eat_again
- hungry ─[/r/HasReaction]→ sad
- hungry ─[/r/LeadsTo]→ is_no_longer_hungry
- hungry ─[/r/Desires]→ to_try_it_again

Selected Inference Edges (JSON):
[
  {"head": "hungry", "relation": "/r/Desires", "tail": "to_eat"},
  {"head": "hungry", "relation": "/r/LeadsTo", "tail": "eats_dinner"},
  {"head": "hungry", "relation": "/r/LeadsTo", "tail": "is_no_longer_hungry"}
]

---

### Example 2: teacher
Dialogue:
S1: Just hanging out with friends and stuff. You know, the usual.
S2: Yeah, I know what you mean. So, what do you think of our new teacher?
S1: She's okay, I guess. She's a little strict, but she seems nice enough.

Central_words:
["friend", "usual", "new_teacher", "teacher", "strict_teacher"]

Candidate commonsense graph:
- new_teacher ─[/r/Desires]→ to_find_a_new_teacher
- new_teacher ─[/r/HasReaction]→ proud
- new_teacher ─[/r/Desires]→ to_understand_the_teacher
- new_teacher ─[/r/Desires]→ to_find_out_why
- teacher ─[/r/HasReaction]→ good
- teacher ─[/r/HasProperty]→ angry
- teacher ─[/r/Desires]→ to_be_heard
- teacher ─[/r/LeadsTo]→ is_fired
- teacher ─[/r/Desires]→ to_show_respect
- teacher ─[/r/HasPrerequisite]→ to_be_able_to_ask_questions
- new_teacher ─[/r/HasReaction]→ delighted
- new_teacher ─[/r/Desires]→ to_ask_for_advice
- new_teacher ─[/r/Desires]→ to_see_his_old_teacher_again
- new_teacher ─[/r/HasPrerequisite]→ to_have_a_relationship_with_her_old_teacher
- new_teacher ─[/r/Desires]→ to_get_advice
- teacher ─[/r/HasReaction]→ excited
- teacher ─[/r/HasReaction]→ interested
- teacher ─[/r/Desires]→ to_be_able_to_ask_questions
- teacher ─[/r/Desires]→ to_spend_more_time_with_the_teacher
- teacher ─[/r/Desires]→ to_be_a_teacher

Selected Inference Edges (JSON):
[
  {"head": "teacher", "relation": "/r/Desires", "tail": "to_show_respect"},
  {"head": "teacher", "relation": "/r/HasReaction", "tail": "interested"},
  {"head": "teacher", "relation": "/r/Desires", "tail": "to_be_able_to_ask_questions"}
]

---

### Example 3: burnt meat
Dialogue:
S1: I can't believe I burnt the meat. I was really looking forward to this meal.
S2: What happened?
S1: I don't know. I was cooking it and then all of a sudden it was burnt.

Central_words:
["meat", "meal", "sudden_event"]

Candidate commonsense graph:
- meal ─[/r/HasReaction]→ proud
- meat ─[/r/Desires]→ to_eat_a_good_meal
- meat ─[/r/HasReaction]→ excited
- meat ─[/r/HasReaction]→ happy
- meat ─[/r/LeadsTo]→ is_a_vegetarian
- meat ─[/r/HasReaction]→ pleased
- meat ─[/r/HasReaction]→ guilty
- meat ─[/r/HasReaction]→ pleased
- meat ─[/r/Desires]→ to_eat
- meal ─[/r/LeadsTo]→ makes_a_delicious_meal

Selected Inference Edges (JSON):
[
  {"head": "meat", "relation": "/r/Desires", "tail": "to_eat"},
  {"head": "meat", "relation": "/r/HasReaction", "tail": "guilty"}
]

---

### Example 4: city council
Dialogue:
S1: Hey, Skye. I've been meaning to talk to you about something.
S2: Hey, what's up?
S1: I wanted to tell you that I've been elected to the city council.

Central_words:
["skye", "city", "city_council"]

Candidate commonsense graph:
- city_council ─[/r/HasReaction]→ pleased
- city_council ─[/r/Desires]→ to_be_involved_in_the_community
- city_council ─[/r/HasPrerequisite]→ to_have_a_reason_to_question_the_mayor

Selected Inference Edges (JSON):
[
  {"head": "city_council", "relation": "/r/Desires", "tail": "to_be_involved_in_the_community"},
  {"head": "city_council", "relation": "/r/HasReaction", "tail": "pleased"}
]

---

### Example 5: lake / relax
Dialogue:
S1: Hey there! Thanks for taking the time to talk with me. It's really nice out here, isn't it?
S2: Yeah, it is. I love coming to this lake to relax and clear my head. There's something about being surrounded by nature that just makes me feel at peace.
S1: I know what you mean. I came out here today specifically to try and de-stress a bit. Work has been hectic lately and I just needed a break.

Central_words:
["lake", "head", "nature", "peace", "work", "hectic_work", "break"]

Candidate commonsense graph:
- lake ─[/r/Desires]→ to_go_to_a_lake
- lake ─[/r/LeadsTo]→ enjoys_the_lake
- lake ─[/r/Desires]→ to_go_swimming
- lake ─[/r/Desires]→ to_relax
- lake ─[/r/HasReaction]→ relaxed
- peace ─[/r/HasPrerequisite]→ to_feel_relaxed
- peace ─[/r/HasPrerequisite]→ to_feel_peaceful

Selected Inference Edges (JSON):
[
  {"head": "lake", "relation": "/r/Desires", "tail": "to_relax"},
  {"head": "lake", "relation": "/r/HasReaction", "tail": "relaxed"},
  {"head": "peace", "relation": "/r/HasPrerequisite", "tail": "to_feel_relaxed"}
]
"""


    prompt = f"""You are an intelligent reasoning assistant.

Task:
Given a dialogue, its central words, and a list of candidate commonsense edges, select the MOST relevant and logically consistent inferences.

Output Requirements:
- Return STRICT JSON ONLY: an array of 1-3 objects.
- Each object must have keys: "head", "relation", "tail".
- "relation" must be a string like "/r/RelatedTo" (no brackets).
- DO NOT force exactly 3 edges. If only 1 or 2 are clearly appropriate, return fewer.
- Use concept-level phrases, avoid placeholders or speaker IDs.
- Avoid redundancy and contradictions.

=== Dialogue ===
{dialogue}

=== Central Words ===
{central_words}

=== Candidate Commonsense Edges ===
{edge_block}

=== Examples ===
{few_shots}
"""
    return prompt


# ----------------------------
# Parse output and filter
# ----------------------------
def parse_output_to_edges(output_text: str) -> list[str]:
    """
    The prompt asks Mistral for strict JSON: [{head, relation, tail}, ...]
    Convert each object to the triple string format expected by step6:
        head ─[/r/Relation]→ tail

    Falls back to bullet-point parsing if JSON is not found.
    """
    # Try JSON first
    json_match = re.search(r"\[.*\]", output_text, re.DOTALL)
    if json_match:
        try:
            items = json.loads(json_match.group())
            result = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                if not all(k in item for k in ("head", "relation", "tail")):
                    continue
                rel = item["relation"].strip()
                if not rel.startswith("/r/"):
                    rel = f"/r/{rel}"
                triple = f"{item['head']} ─[{rel}]→ {item['tail']}"
                result.append(triple)
            if result:
                return result[:3]
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # Fallback: bullet-point format  head ─[/r/...]→ tail
    lines = output_text.strip().splitlines()
    selected = []
    for line in lines:
        line = line.strip("- ").strip()
        if "[" not in line or "]→" not in line:
            continue
        if any(bad in line.lower() for bad in ["concept1", "jan", "s1"]):
            continue
        selected.append(line)
    return selected[:3]


# ----------------------------
# Step 5 main pipeline
# ----------------------------
def inference_selection(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = load_mistral_model(max_new_tokens=256, temperature=0.3, use_cache=False)
    print(f"Running step5 on {len(list(input_dir.glob('*.json')))} samples using Mistral...")

    DONE_IDS = set(range(1, 65)) | set(range(67, 74)) | set(range(75, 101)) # 跳过 1–6, 10–64, 100
    SKIP_IF_EXISTS = True  # 断点续跑：输出已存在就跳过

    def parse_id(p: Path):
        try:
            return int(p.stem)  # "18.json" -> 18
        except ValueError:
            return None

    # 数字自然排序（避免 1,10,100,11,... 的字典序）
    files = sorted(
        input_dir.glob("*.json"),
        key=lambda p: (parse_id(p) is None, parse_id(p) if parse_id(p) is not None else p.name)
    )

    for file in tqdm(files, desc="Processing"):
        fid = parse_id(file)

        # 1) 按文件编号跳过
        if fid is not None and fid in DONE_IDS:
            print(f"[Skip by file id] {fid} -> {file.name}")
            continue

        # 2) 断点续跑：已有输出则跳
        out_path = output_dir / file.name
        if SKIP_IF_EXISTS and out_path.exists():
            print(f"[Skip exists] -> {file.name}")
            continue

        # 3) 正常处理
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        dialogue = data["dialogue_context"]
        central_words = data["central_words"]
        edge_list = data["final_edges"]

        prompt = format_prompt(dialogue, central_words, edge_list)

        # 顺序单条生成，显存更稳
        resp = pipe(prompt, truncation=True, return_full_text=False)[0]["generated_text"]
        selected_edges = parse_output_to_edges(resp)

        out_obj = {
            "dialogue_context": dialogue,
            "central_words": central_words,
            "selected_inference_edges": selected_edges
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2, ensure_ascii=False)

    print(f"Step 5 completed. Output saved to {output_dir}")


if __name__ == "__main__":
    inference_selection(
        input_dir="Sense2Say/intermedia_data/step4_outputs",
        output_dir="Sense2Say/intermedia_data/step5_outputs"
    )
