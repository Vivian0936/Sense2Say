import argparse
import json
import re
from pathlib import Path

import yaml

from src.knowledge.conceptnet import extract_central_graph
from src.knowledge.soda_retriever import SODARetriever
from src.models.llm import load_mistral_model
from src.reasoning.concept_refiner import refine_concepts_with_mistral, build_mapping, replace_graph_nodes
from src.reasoning.graph_merger import merge_inference
from src.reasoning.inference_selector import inference_selection
from src.reasoning.response_generator import generate_response


ROOT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(path: str | Path = ROOT_DIR / "configs" / "pipeline_config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Shared helper: filter out dialogues with no turns upfront
# This ensures step1/step3/step4 all operate on the *same* index sequence,
# so file 17.json from step1 always corresponds to file 17.json from step3.
# ---------------------------------------------------------------------------
def load_valid_dialogues(input_file: str | Path) -> list:
    with open(input_file, "r", encoding="utf-8") as f:
        all_dialogues = json.load(f)
    valid = [d for d in all_dialogues if d.get("turns")]
    skipped = len(all_dialogues) - len(valid)
    if skipped:
        print(f"[INFO] Skipped {skipped} dialogues with no turns.")
    return valid


# ---------------------------------------------------------------------------
# Step 1 — ConceptNet graph construction
# ---------------------------------------------------------------------------
def step1(input_file: str | Path, output_dir: str | Path, cfg: dict):
    dialogues = load_valid_dialogues(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_neighbors = cfg["conceptnet"]["max_neighbors"]
    limit_nodes   = cfg["conceptnet"]["limit_nodes"]

    for idx, entry in enumerate(dialogues, start=1):
        dialogue_id = entry["dialogue_id"]
        utterances  = [t["utt"] for t in entry["turns"]]

        G, zero_hop_nodes = extract_central_graph(
            utterances, max_neighbors=max_neighbors, limit_nodes=limit_nodes
        )

        out = {
            "dialogue_id":    dialogue_id,
            "zero_hop_nodes": zero_hop_nodes,
            "nodes":          list(G.nodes),
            "edges": [
                {"source": u, "target": v, "label": d["label"]}
                for u, v, d in G.edges(data=True)
            ],
        }
        out_path = output_dir / f"{idx}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[Step1] Saved {out_path}")


# ---------------------------------------------------------------------------
# Step 2 — LLM concept refinement
# ---------------------------------------------------------------------------
def step2(input_dir: str | Path, output_dir: str | Path, cfg: dict):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pipe = load_mistral_model()
    pipe_kwargs = dict(cfg["concept_refinement"])

    input_files = sorted(
        [f.name for f in input_dir.glob("*.json")],
        key=lambda x: int(x.split(".")[0]),
    )

    for fname in input_files:
        in_path = input_dir / fname
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        original_nodes   = data["zero_hop_nodes"]
        edges            = data["edges"]
        dialogue_context = " | ".join(original_nodes)

        refined_dict          = refine_concepts_with_mistral(pipe, original_nodes, dialogue_context, pipe_kwargs=pipe_kwargs)
        mapping, refined_nodes = build_mapping(refined_dict)

        original_triples = [f"{e['source']} ─[{e['label']}]→ {e['target']}" for e in edges]
        replaced_triples = replace_graph_nodes(original_triples, mapping)

        new_edges = []
        for triple in replaced_triples:
            m = re.match(r"(.+?) ─\[(.+?)\]→ (.+)", triple)
            if m:
                src, label, tgt = m.groups()
                new_edges.append({"source": src, "target": tgt, "label": label})

        out_data = {
            "dialogue_id":   data["dialogue_id"],
            "original_nodes": original_nodes,
            "refined_nodes":  refined_nodes,
            "mapping":        mapping,
            "edges":          new_edges,
        }
        out_path = output_dir / fname
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)
        print(f"[Step2] Refined & saved: {out_path}")


# ---------------------------------------------------------------------------
# Step 3 — SODA retrieval
# ---------------------------------------------------------------------------
def step3(input_file: str | Path, output_dir: str | Path, cfg: dict):
    dialogues = load_valid_dialogues(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    soda_cfg  = cfg["soda"]
    retriever = SODARetriever(
        top_k=soda_cfg["top_k"],
        threshold=soda_cfg["threshold"],
        split=soda_cfg["split"],
    )

    for idx, entry in enumerate(dialogues, start=1):
        queries  = [t["utt"] for t in entry["turns"]]
        results  = retriever.batch_search(queries, k=soda_cfg["top_k"])
        out_path = output_dir / f"soda_hits_{idx}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"[Step3] [{idx}/{len(dialogues)}] Saved {out_path}")


# ---------------------------------------------------------------------------
# Step 4 — Merge ConceptNet + SODA inferences
# ---------------------------------------------------------------------------
def step4(refined_dir: str | Path, soda_dir: str | Path, dialogue_file: str | Path, output_dir: str | Path, cfg: dict):
    refined_dir = Path(refined_dir)
    soda_dir = Path(soda_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pipe          = load_mistral_model()
    dialogues     = load_valid_dialogues(dialogue_file)
    sim_threshold = cfg["inference"]["sim_threshold"]
    max_edges     = cfg["inference"]["max_edges"]

    for idx, dialogue in enumerate(dialogues, start=1):
        context = "\n".join([
            f"{turn.get('sid', 'S')}: {turn.get('utt', '')}"
            for turn in dialogue["turns"]
        ])

        refined_path = refined_dir / f"{idx}.json"
        soda_path = soda_dir / f"soda_hits_{idx}.json"
        out_path = output_dir / f"{idx}.json"

        if not refined_path.exists():
            print(f"[Step4] Missing {refined_path}, skipping.")
            continue
        if not soda_path.exists():
            print(f"[Step4] Missing {soda_path}, skipping.")
            continue

        merge_inference(
            mistral_pipe=pipe,
            refined_path=refined_path,
            soda_infer_path=soda_path,
            dialogue_context=context,
            out_path=out_path,
            sim_threshold=sim_threshold,
            max_edges=max_edges,
        )


# ---------------------------------------------------------------------------
# Step 5 — Inference selection
# ---------------------------------------------------------------------------
def step5(step4_dir: str | Path, output_dir: str | Path, cfg: dict):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model_kwargs = dict(cfg["inference_selection"])
    inference_selection(input_dir=step4_dir, output_dir=output_dir, model_kwargs=model_kwargs)


# ---------------------------------------------------------------------------
# Step 6 — Response generation
# ---------------------------------------------------------------------------
def step6(step5_dir: str | Path, output_dir: str | Path, cfg: dict):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model_kwargs = dict(cfg["response_generation"])
    generate_response(input_dir=step5_dir, output_dir=output_dir, model_kwargs=model_kwargs)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sense2Say pipeline")
    parser.add_argument(
        "--steps", nargs="+", type=int, choices=[1, 2, 3, 4, 5, 6],
        default=[1, 3, 2, 4, 5, 6],
        help="Steps to run in order (default: all). Example: --steps 1 3",
    )
    parser.add_argument(
        "--config", default=str(ROOT_DIR / "configs" / "pipeline_config.yaml"),
        help="Path to config YAML",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    input_file = ROOT_DIR / "data" / "dialogues.json"
    step1_out  = ROOT_DIR / "outputs" / "intermediate" / "step1"
    step2_out  = ROOT_DIR / "outputs" / "intermediate" / "step2"
    step3_out  = ROOT_DIR / "outputs" / "intermediate" / "step3"
    step4_out  = ROOT_DIR / "outputs" / "intermediate" / "step4"
    step5_out  = ROOT_DIR / "outputs" / "intermediate" / "step5"
    step6_out  = ROOT_DIR / "outputs" / "intermediate" / "step6"

    runners = {
        1: lambda: step1(input_file, step1_out, cfg),
        2: lambda: step2(step1_out,  step2_out, cfg),
        3: lambda: step3(input_file, step3_out, cfg),
        4: lambda: step4(step2_out, step3_out, input_file, step4_out, cfg),
        5: lambda: step5(step4_out,  step5_out, cfg),
        6: lambda: step6(step5_out,  step6_out, cfg),
    }

    for step_id in args.steps:
        print(f"\n{'='*50}\nRunning Step {step_id}\n{'='*50}")
        runners[step_id]()
