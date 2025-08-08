import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, pipeline
from sentence_transformers import SentenceTransformer

_SENT_SPLIT_RE = re.compile(r'(?<=[\.!\?])\s+')

def load_mistral_model():
    model_id = "mistralai/Mistral-7B-Instruct-v0.3"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
        pad_token_id=tokenizer.pad_token_id
    )

    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return pipe


def extract_head_text(inf_string):
    match = re.search(r"PersonX (.+?) —\[.*?\]→", inf_string)
    return match.group(1) if match else None


def convert_to_triple(concept, rel, tail):
    relation_map = {
        "xEffect": "/r/LeadsTo",
        "xAttr": "/r/HasProperty",
        "xIntent": "/r/Desires",
        "xReact": "/r/HasReaction",
        "xWant": "/r/Desires",
        "xNeed": "/r/HasPrerequisite"
    }
    relation = relation_map.get(rel.strip(), "/r/RelatedTo")
    tail = tail.strip().replace(" ", "_")
    return f"{concept} ─[{relation}]→ {tail}"


def filter_with_gpt(pipe, context, candidate_edges, max_return=10):
    prompt = (
        f"You are given a dialogue context and some candidate reasoning triples. "
        f"Please choose up to {max_return} triples that are coherent and meaningful in the context, "
        f"and return them as a list in the same format.\n\n"
        f"Context:\n{context}\n\n"
        f"Candidates:\n" + "\n".join(candidate_edges)
    )

    out = pipe(prompt, max_new_tokens=256, do_sample=False)[0]["generated_text"]
    matches = re.findall(r"(.+?) ─\[.+?\]→ .+", out)
    return [line for line in candidate_edges if any(m.strip() in line for m in matches)]


# def merge_inference(
#     mistral_pipe,
#     refined_path,
#     soda_infer_path,
#     dialogue_context,
#     out_path,
#     sim_threshold=0.72
# ):
#     # Load refined concepts and SODA results
#     with open(refined_path, "r", encoding="utf-8") as f:
#         data = json.load(f)
#     with open(soda_infer_path, "r", encoding="utf-8") as f:
#         soda = json.load(f)

#     refined_nodes = data["refined_nodes"]
#     central_words = [n.replace(" ", "_") for n in refined_nodes]

#     all_soda_lines = []
#     for query_results in soda.values():
#         all_soda_lines.extend([f"{hit['score']:.3f}   {hit['head']} —[{hit['relation']}]→ {hit['tail']}" for hit in query_results])

#     # Prepare encoder
#     embedder = SentenceTransformer("all-MiniLM-L6-v2")
#     central_embeds = embedder.encode(central_words, normalize_embeddings=True)

#     selected_edges = []
#     for line in all_soda_lines:
#         try:
#             _, rest = line.split("   ", 1)
#             left, rel_tail = rest.split(" —[")
#             rel, tail = rel_tail.split("]→")
#             head = extract_head_text(rest)
#             if not head:
#                 continue
#             head_emb = embedder.encode([head], normalize_embeddings=True)[0]
#             sims = np.dot(central_embeds, head_emb)
#             best_idx = int(np.argmax(sims))
#             if sims[best_idx] > sim_threshold:
#                 src = central_words[best_idx]
#                 triple = convert_to_triple(src, rel, tail)
#                 selected_edges.append(triple)
#         except Exception as e:
#             print("skip:", line, e)

#     final_edges = filter_with_gpt(mistral_pipe, dialogue_context, selected_edges, max_return=10)

#     with open(out_path, "w", encoding="utf-8") as f:
#         json.dump({
#             "dialogue_context": dialogue_context,
#             "central_words": central_words,
#             "final_edges": final_edges
#         }, f, indent=2, ensure_ascii=False)

#     print(f"[Step 4] Merged reasoning graph saved to {out_path}")

def merge_inference(
    mistral_pipe,
    refined_path,
    soda_infer_path,
    dialogue_context,
    out_path,
    sim_threshold=0.65
):
    # 1. 读取数据
    with open(refined_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(soda_infer_path, "r", encoding="utf-8") as f:
        soda = json.load(f)

    refined_nodes = data["refined_nodes"]

    # 编码时用自然短语（把下划线改回空格）
    natural_central_words = [n.replace("_", " ") for n in refined_nodes]
    central_embeds = SentenceTransformer("all-MiniLM-L6-v2").encode(
        natural_central_words, normalize_embeddings=True
    )

    # 输出时还是用下划线版本
    central_words_out = [n.replace(" ", "_") for n in natural_central_words]

    # 收集所有 SODA 命中
    all_soda_lines = []
    for query_results in soda.values():
        all_soda_lines.extend([
            f"{hit['score']:.3f}   {hit['head']} —[{hit['relation']}]→ {hit['tail']}"
            for hit in query_results
        ])

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    selected_edges = []

    for line in all_soda_lines:
        try:
            _, rest = line.split("   ", 1)
            left, rel_tail = rest.split(" —[")
            rel, tail = rel_tail.split("]→")
            head = extract_head_text(rest)
            if not head:
                continue

            head_emb = embedder.encode([head], normalize_embeddings=True)[0]
            sims = np.dot(central_embeds, head_emb)
            best_idx = int(np.argmax(sims))

            if sims[best_idx] > sim_threshold:
                src = central_words_out[best_idx]  # 输出用下划线形式
                triple = convert_to_triple(src, rel, tail)
                selected_edges.append(triple)
        except Exception as e:
            print("skip:", line, e)

    final_edges = filter_with_gpt(mistral_pipe, dialogue_context, selected_edges, max_return=10)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "dialogue_context": dialogue_context,
            "central_words": central_words_out,
            "final_edges": final_edges
        }, f, indent=2, ensure_ascii=False)

    print(f"[Step 4] Merged reasoning graph saved to {out_path}")

    
# === DEMO ===
if __name__ == "__main__":
    mistral = load_mistral_model()

    dialogue_context = "\n".join([
        "Speaker1: I just got elected to be the President of the club.",
        "Speaker2: Wow, that's amazing. What is your role?",
        "Speaker1: I provide financial support to the members."
    ])

    merge_inference(
        mistral_pipe=mistral,
        refined_path="/people/yixing/Sense2Say/intermedia_data/step2_outputs/1.json",
        soda_infer_path="/people/yixing/Sense2Say/intermedia_data/step3_outputs/soda_hits_1.json",
        dialogue_context=dialogue_context,
        out_path="/people/yixing/Sense2Say/intermedia_data/step4_outputs/1.json",
        sim_threshold=0.63
    )
