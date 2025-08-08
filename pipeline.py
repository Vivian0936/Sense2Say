import json
import os
import re
import networkx as nx  

from steps.step1 import extract_central_graph   
from steps.step2 import (
    load_mistral_model,
    refine_concepts_with_mistral,
    build_mapping,
    replace_graph_nodes
)
from steps.step3 import SODARetriever
from steps.step4 import merge_inference
from steps.step5 import inference_selection
from steps.step6 import generate_response


def process_dialogue(dialogue_id, turns, output_dir, idx):
    dialogue = [t["utt"] for t in turns]
    G, zero_hop_nodes = extract_central_graph(dialogue, max_neighbors=3, limit_nodes=50)

    out_path = os.path.join(output_dir, f"{idx}.json")

    output_data = {
        "dialogue_id": dialogue_id,
        "zero_hop_nodes": zero_hop_nodes,
        "nodes": list(G.nodes),
        "edges": [
            {"source": u, "target": v, "label": d["label"]}
            for u, v, d in G.edges(data=True)
        ]
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"Saved: {out_path}")


def step1(input_file, output_dir):
    with open(input_file, "r", encoding="utf-8") as f:
        all_dialogues = json.load(f)

    os.makedirs(output_dir, exist_ok=True)

    for idx, entry in enumerate(all_dialogues, start=1):
        dialogue_id = entry["dialogue_id"]
        turns = entry.get("turns", [])
        if not turns:
            continue
        process_dialogue(dialogue_id, turns, output_dir, idx)

def step2(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    pipe = load_mistral_model()

    input_files = sorted([
        f for f in os.listdir(input_dir)
        if f.endswith(".json")
    ], key=lambda x: int(x.split(".")[0]))  

    for f in input_files:
        in_path = os.path.join(input_dir, f)
        with open(in_path, "r", encoding="utf-8") as infile:
            data = json.load(infile)

        dialogue_id = data["dialogue_id"]
        original_nodes = data["zero_hop_nodes"]
        edges = data["edges"]

        # 简化 context 输入
        dialogue_context = " | ".join(original_nodes)

        # Step 2a: refine concepts
        refined_dict = refine_concepts_with_mistral(pipe, original_nodes, dialogue_context)
        mapping, refined_nodes = build_mapping(refined_dict)

        # Step 2b: 替换图中的节点名（在 edge 三元组中）
        original_triples = [f"{e['source']} ─[{e['label']}]→ {e['target']}" for e in edges]
        replaced_triples = replace_graph_nodes(original_triples, mapping)

        # Step 2c: 恢复为结构化 edge 格式
        new_edges = []
        for triple in replaced_triples:
            match = re.match(r"(.+?) ─\[(.+?)\]→ (.+)", triple)
            if match:
                src, label, tgt = match.groups()
                new_edges.append({"source": src, "target": tgt, "label": label})

        # Step 2d: 保存结果
        out_data = {
            "dialogue_id": dialogue_id,
            "original_nodes": original_nodes,
            "refined_nodes": refined_nodes,
            "mapping": mapping,
            "edges": new_edges
        }

        out_path = os.path.join(output_dir, f)
        with open(out_path, "w", encoding="utf-8") as out_f:
            json.dump(out_data, out_f, ensure_ascii=False, indent=2)

        print(f"Refined & saved: {out_path}")

def step3(dialogue_dir: str, output_dir: str, k: int = 20, threshold: float = 0.35):
    with open(input_file, "r", encoding="utf-8") as f:
        all_dialogues = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    retriever = SODARetriever(top_k=k)

    for idx, entry in enumerate(all_dialogues, start=1):
        dialogue_id = entry["dialogue_id"]
        turns = entry.get("turns", [])
        if not turns:
            continue

        queries = [turn["utt"] for turn in turns]

        results = retriever.batch_search(queries, k=k)

        out_path = os.path.join(output_dir, f"soda_hits_{idx}.json")
        with open(out_path, "w", encoding="utf-8") as out_f:
            json.dump(results, out_f, ensure_ascii=False, indent=2)

        print(f"[{idx}/{len(all_dialogues)}] Saved SODA hits {out_path}")

def step4(refined_dir, soda_dir, dialogue_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    pipe = load_mistral_model()

    with open(dialogue_file, "r", encoding="utf-8") as f:
        dialogues = json.load(f)

    for idx, dialogue in enumerate(dialogues, start=1):
        context = "\n".join([f"{turn['sid']}: {turn['utt']}" for turn in dialogue["turns"]])

        refined_path = os.path.join(refined_dir, f"{idx}.json")
        soda_path = os.path.join(soda_dir, f"soda_hits_{idx}.json")
        out_path = os.path.join(output_dir, f"{idx}.json")

        merge_inference(
            mistral_pipe=pipe,
            refined_path=refined_path,
            soda_infer_path=soda_path,
            dialogue_context=context,
            out_path=out_path,
            sim_threshold=0.55
        )

def step5(step4_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    inference_selection(
        input_dir=step4_dir,
        output_dir=output_dir
    )

def step6(step5_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    generate_response(
        input_dir=step5_dir,
        output_dir=output_dir
    )

if __name__ == "__main__":
    file_path = "intermedia_data"
    input_file = os.path.join(file_path, "dialogues.json")


    step1_out = os.path.join(file_path, "step1_outputs")
    step2_out = os.path.join(file_path, "step2_outputs")
    step3_out = os.path.join(file_path, "step3_outputs")
    step4_out = os.path.join(file_path, "step4_outputs")
    step5_out = os.path.join(file_path, "step5_outputs")
    step6_out = os.path.join(file_path, "step6_outputs")

    # step1(input_file, step1_out)
    # step3(input_file, step3_out)
    # step2(step1_out, step2_out)
    # step4(step2_out, step3_out, input_file, step4_out)
    # step5(step4_out, step5_out)
    # step6(step5_out, step6_out)