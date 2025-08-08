import json, glob, os

STEP2_DIR = "/people/yixing/Sense2Say/intermedia_data/step2_outputs"
PROMPT_EX_PATH = "/people/yixing/Sense2Say/intermedia_data/prompt_examples.json"
OUT_PATH = "/people/yixing/Sense2Say/intermedia_data/prompt_examples_block.txt"
MAX_EXAMPLES = 10  # 你想放多少个例子到system_prompt

def norm_id(v):
    return None if v is None else str(v).strip()

def load_context_map(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ctx_map = {}

    # 你的文件就是一个 list，每个元素有 dialogue_id 和 turns
    if isinstance(data, list):
        items = data
    else:
        items = data.get("items") or data.get("data") or data.get("examples") or []
        if not items and isinstance(data, dict):
            # 兜底：{dialogue_id: {...}}
            for k, v in data.items():
                if isinstance(v, dict):
                    v = v.copy()
                    v.setdefault("dialogue_id", k)
                    items.append(v)

    for it in items:
        did = norm_id(it.get("dialogue_id") or it.get("id"))
        ctx = None

        # 优先用你现在的 turns 拼接
        turns = it.get("turns")
        if isinstance(turns, list) and turns:
            # 形如 "1. xxx\n2. yyy\n3. zzz"
            lines = []
            for i, t in enumerate(turns, 1):
                utt = t.get("utt")
                if utt:
                    lines.append(f"{i}. {utt}")
            if lines:
                ctx = "\n".join(lines)

        # 兼容其他可能字段
        if not ctx:
            ctx = it.get("dialogue_context") or it.get("context") or it.get("dialogue")
            if isinstance(ctx, list):
                ctx = "\n".join(ctx)

        if did and ctx:
            ctx_map[did] = ctx.strip()

    return ctx_map

def iter_step2_files(step2_dir):
    for p in sorted(glob.glob(os.path.join(step2_dir, "*.json"))):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        did = norm_id(data.get("dialogue_id") or data.get("id"))
        nodes = data.get("original_nodes") or data.get("zero_hop_nodes")
        mapping = data.get("mapping") or data.get("refined") or data.get("result")
        yield p, did, nodes, mapping

def to_block(ctx, nodes, mapping):
    nodes_lines = "\n".join(f"- {n}" for n in nodes)
    mapping_json = json.dumps(mapping, ensure_ascii=False, indent=2)
    return (
        "Dialogue context:\n"
        f"{ctx}\n\n"
        "Original nodes:\n"
        f"{nodes_lines}\n\n"
        "Expected JSON:\n"
        f"{mapping_json}\n\n"
    )

def main():
    ctx_map = load_context_map(PROMPT_EX_PATH)
    print(f"[INFO] 读取到对话上下文条数: {len(ctx_map)}")

    matched, unmatched = [], []
    for p, did, nodes, mapping in iter_step2_files(STEP2_DIR):
        if not did or did not in ctx_map:
            unmatched.append((did, os.path.basename(p)))
            continue
        if not nodes or not mapping:
            print(f"[WARN] 跳过 {p}（缺少 original_nodes 或 mapping）")
            continue
        matched.append((did, ctx_map[did], nodes, mapping))

    print(f"[INFO] step2 文件数: {len(list(glob.glob(os.path.join(STEP2_DIR, '*.json'))))} | 可匹配的: {len(matched)} | 不匹配的: {len(unmatched)}")
    if unmatched:
        print("[DEBUG] 无法匹配的 dialogue_id：")
        for did, fn in unmatched[:20]:
            print("  -", repr(did), "<-", fn)

    if not matched:
        raise RuntimeError("没拼到任何示例：检查 dialogue_id 是否一致（例如 example_01 vs example_1）。")

    blocks = [to_block(ctx, nodes, mapping) for _, ctx, nodes, mapping in matched[:MAX_EXAMPLES]]
    text = "### Examples\n" + "\n".join(blocks)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[OK] 已生成 Examples 到 {OUT_PATH}")

if __name__ == "__main__":
    main()
