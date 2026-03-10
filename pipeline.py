from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from tqdm import tqdm

from src.knowledge.atomic import retrieve_atomic
from src.knowledge.conceptnet import retrieve_conceptnet
from src.knowledge.visual_genome import retrieve_visual_genome
from src.knowledge.wikidata import retrieve_wikidata
from src.models.llm import load_mistral_model
from src.reasoning.fact_evaluator import evaluate_facts
from src.reasoning.knowledge_router import route_knowledge
from src.reasoning.query_analyzer import analyze_queries
from src.reasoning.reasoner import derive_conclusion
from src.reasoning.response_generator import generate_response_single
from src.reasoning.topic_planner import plan_topics

ROOT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(path: str | Path = ROOT_DIR / "configs" / "pipeline_config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_valid_dialogues(input_file: str | Path) -> list:
    with open(input_file, "r", encoding="utf-8") as f:
        all_dialogues = json.load(f)
    valid = [d for d in all_dialogues if d.get("turns")]
    skipped = len(all_dialogues) - len(valid)
    if skipped:
        print(f"[INFO] Skipped {skipped} dialogues with no turns.")
    return valid


def _format_dialogue(entry: dict) -> str:
    return "\n".join(
        f"{turn.get('sid', 'S')}: {turn.get('utt', '')}"
        for turn in entry["turns"]
    )


# ---------------------------------------------------------------------------
# Multi-source retrieval
# ---------------------------------------------------------------------------
def retrieve_multi_source(concepts: list, subtypes: list, cfg: dict) -> list:
    """
    Retrieve facts from multiple knowledge sources based on the selected subtypes.

    Args:
        concepts: list of concept/query strings to look up
        subtypes: list of knowledge subtypes (physical, social, causal, temporal, spatial)
        cfg: full pipeline config dict

    Returns:
        Deduplicated list of fact strings from all relevant sources.
    """
    cn_cfg = cfg.get("conceptnet", {})
    atomic_cfg = cfg.get("atomic", {})
    wikidata_cfg = cfg.get("wikidata", {})
    vg_cfg = cfg.get("visual_genome", {})

    all_facts = []
    seen = set()

    def _add(triples):
        for t in triples:
            if t not in seen:
                all_facts.append(t)
                seen.add(t)

    for subtype in subtypes:
        if subtype == "physical":
            triples = retrieve_conceptnet(
                concepts,
                subtype="physical",
                max_neighbors=cn_cfg.get("max_neighbors", 3),
            )
            _add(triples)

        elif subtype == "social":
            triples = retrieve_atomic(
                concepts,
                subtype="social",
                top_k=atomic_cfg.get("top_k", 20),
                threshold=atomic_cfg.get("threshold", 0.45),
                split=atomic_cfg.get("split", "train[:100000]"),
            )
            _add(triples)

        elif subtype == "causal":
            # ATOMIC: event-level causal reasoning (xReason, xEffect, HinderedBy, ...)
            triples = retrieve_atomic(
                concepts,
                subtype="causal",
                top_k=atomic_cfg.get("top_k", 20),
                threshold=atomic_cfg.get("threshold", 0.45),
                split=atomic_cfg.get("split", "train[:100000]"),
            )
            _add(triples)
            # ConceptNet: structural causal/prerequisite edges (HasPrerequisite, Causes)
            # e.g. "car_wash → HasPrerequisite → car"
            cn_triples = retrieve_conceptnet(
                concepts,
                subtype="temporal",
                max_neighbors=cn_cfg.get("max_neighbors", 3),
            )
            _add(cn_triples)

        elif subtype == "temporal":
            # ConceptNet temporal edges
            cn_triples = retrieve_conceptnet(
                concepts,
                subtype="temporal",
                max_neighbors=cn_cfg.get("max_neighbors", 3),
            )
            _add(cn_triples)
            # Wikidata factual/temporal properties
            wd_triples = retrieve_wikidata(
                concepts,
                max_per_concept=wikidata_cfg.get("max_per_concept", 5),
            )
            _add(wd_triples)

        elif subtype == "spatial":
            triples = retrieve_visual_genome(
                concepts,
                max_hits=vg_cfg.get("max_hits", 10),
            )
            _add(triples)

    return all_facts


# ---------------------------------------------------------------------------
# Single dialogue: full 6-LLM-call pipeline
# ---------------------------------------------------------------------------
def process_single(dialogue_str: str, cfg: dict, pipe) -> dict:
    qa_cfg   = cfg["query_analysis"]
    tp_cfg   = cfg["topic_planning"]
    kr_cfg   = cfg["knowledge_routing"]
    fe_cfg   = cfg["fact_evaluation"]
    rs_cfg   = cfg["reasoning"]
    rg_cfg   = cfg["response_generation"]
    ret_cfg  = cfg["retrieval"]

    # ── LLM Calls 1 & 2 — Query Analysis and Topic Planning ─────────────────
    # Logically parallel; run sequentially on a single GPU
    queries = analyze_queries(dialogue_str, pipe, qa_cfg)
    topics  = plan_topics(dialogue_str, pipe, tp_cfg)

    # ── LLM Call 3 — Knowledge Router ───────────────────────────────────────
    subtypes = route_knowledge(
        explicit_queries=queries["explicit_queries"],
        implicit_queries=queries["implicit_queries"],
        maintain_topics=topics["maintain_topics"],
        extend_topics=topics["extend_topics"],
        pipe=pipe,
        model_kwargs=kr_cfg,
    )

    # ── Retrieval loop with iterative refinement ─────────────────────────────
    all_concepts = list(dict.fromkeys(
        queries["explicit_queries"] + queries["implicit_queries"]
    ))
    max_iterations = ret_cfg.get("max_iterations", 2)
    selected_facts: list = []

    for attempt in range(max_iterations + 1):
        # Retrieve from all selected sources
        facts = retrieve_multi_source(all_concepts, subtypes, cfg)

        # ── LLM Call 4 — Fact Filtering ──────────────────────────────────────
        eval_result = evaluate_facts(dialogue_str, facts, pipe, fe_cfg)

        if eval_result["is_sufficient"] or attempt >= max_iterations:
            selected_facts = eval_result["selected_facts"]
            break

        # Refine queries and retry
        refined = eval_result.get("refined_queries", [])
        if refined:
            all_concepts = list(dict.fromkeys(refined + all_concepts))

    # ── LLM Call 5 — Commonsense Reasoning ───────────────────────────────────
    reasoning_result = derive_conclusion(dialogue_str, selected_facts, pipe, rs_cfg)

    # ── LLM Call 6 — Response Generation ────────────────────────────────────
    response = generate_response_single(
        dialogue_str, selected_facts, pipe, rg_cfg,
        conclusion=reasoning_result.get("conclusion"),
        queries=queries, topics=topics,
    )

    return {
        "dialogue_context": dialogue_str,
        "queries":          queries,
        "topics":           topics,
        "subtypes":         subtypes,
        "selected_facts":   selected_facts,
        "reasoning":        reasoning_result,
        "response":         response,
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------
def run_batch(input_file: str | Path, output_dir: str | Path, cfg: dict, pipe):
    dialogues  = load_valid_dialogues(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running pipeline on {len(dialogues)} dialogues → {output_dir}")

    for idx, entry in enumerate(tqdm(dialogues, desc="Pipeline"), start=1):
        out_path = output_dir / f"{idx}.json"
        if out_path.exists():
            continue  # resume: skip completed

        dialogue_str = _format_dialogue(entry)
        result = process_single(dialogue_str, cfg, pipe)
        result["dialogue_id"] = entry.get("dialogue_id", idx)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Done. Outputs in {output_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sense2Say pipeline")
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "pipeline_config.yaml"))
    parser.add_argument("--input",  default=str(ROOT_DIR / "data" / "dialogues.json"))
    parser.add_argument("--output", default=str(ROOT_DIR / "outputs" / "responses"))
    parser.add_argument(
        "--single",
        metavar="DIALOGUE",
        help="Run on a single dialogue string instead of the full dataset (for debugging)",
    )
    args = parser.parse_args()

    cfg  = load_config(args.config)
    pipe = load_mistral_model()

    if args.single:
        result = process_single(args.single, cfg, pipe)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        run_batch(args.input, args.output, cfg, pipe)
