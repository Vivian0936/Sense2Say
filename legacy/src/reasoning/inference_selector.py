import json
import re
from pathlib import Path
from tqdm import tqdm

from src.models.llm import load_mistral_model

# 65, 66, 74

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


# ----------------------------
# Prompt formatting (Example moved to END)
# ----------------------------
def format_prompt(dialogue: str, central_words: list[str], edges: list[str]) -> str:
    edge_block = "\n".join(f"- {e}" for e in edges)

    with open(_PROMPTS_DIR / "select_few_shots.txt", "r", encoding="utf-8") as f:
        few_shots = f.read()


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
def inference_selection(input_dir, output_dir, model_kwargs: dict | None = None):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    kwargs = model_kwargs or {"max_new_tokens": 256, "temperature": 0.3, "use_cache": False}
    pipe = load_mistral_model(**kwargs)
    print(f"Running step5 on {len(list(input_dir.glob('*.json')))} samples using Mistral...")

    SKIP_IF_EXISTS = True  # resume: skip files that already have output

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
        # 断点续跑：已有输出则跳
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

        # Hallucination guard: reject edges not in candidate list, fallback to top-3
        valid_edges = [e for e in selected_edges if e in edge_list]
        if not valid_edges:
            valid_edges = edge_list[:3]
        selected_edges = valid_edges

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
        input_dir="outputs/intermediate/step4",
        output_dir="outputs/intermediate/step5",
    )
