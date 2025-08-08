# -*- coding: utf-8 -*-
"""
Offline + Online ConceptNet One-hop Search
==========================================
> first search offline
"""

import csv
import gzip
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple


def build_conceptnet_index(csv_path: str, max_neighbors: int = 50, cache_file: str = "/people/yixing/Sense2Say/knowledgeGraph/conceptnet_index.pkl"):
    """
    Optimized ConceptNet offline index: mimics API behavior by:
    1) keeping only meaningful relations,
    2) filtering weight <=1,
    3) sorting by weight before truncating.
    """
    import csv, gzip, pickle, os, json
    from collections import defaultdict

    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            print(f"[INFO] Loading cached ConceptNet index from {cache_file}...")
            return pickle.load(f)

    print(f"[INFO] Building ConceptNet index from {csv_path}...")
    allowed_relations = {"/r/RelatedTo", "/r/CapableOf", "/r/HasProperty", "/r/UsedFor","/r/IsA", "/r/AtLocation", "/r/PartOf"}
    temp_store = defaultdict(list)

    with gzip.open(csv_path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 5 or not row[0].startswith("/a/"):
                continue
            rel, start, end = row[1], row[2], row[3]
            # ---- parse weight from JSON in row[4] ----
            try:
                weight_info = json.loads(row[4])
                weight = float(weight_info.get("weight", 0))
            except Exception:
                weight = 0
            # ---- filtering ----
            if rel not in allowed_relations or weight <= 1:
                continue
            if not (start.startswith("/c/en/") and end.startswith("/c/en/")):
                continue

            s = start.split("/c/en/")[-1]
            t = end.split("/c/en/")[-1]
            temp_store[s].append((weight, rel, t))
            temp_store[t].append((weight, rel, s))  # 双向

    # ---- sorting and truncating ----
    index = defaultdict(list)
    for concept, edges in temp_store.items():
        edges_sorted = sorted(edges, key=lambda x: x[0], reverse=True)[:max_neighbors]
        index[concept] = [(rel, t) for _, rel, t in edges_sorted]

    with open(cache_file, "wb") as f:
        pickle.dump(index, f)
    print(f"[INFO] Index built and saved to {cache_file}.")
    return index

# -----------------------------
# 2. offline one-hop search
# -----------------------------
def _one_hop_offline(concept: str, index_dict: Dict[str, List[Tuple[str, str]]]) -> List[Tuple[str, str]]:
    """
    Return one-hop neighbors from local ConceptNet index.
    """
    return index_dict.get(concept, [])

# -----------------------------
# 3. CentralGraphBuilder 
# -----------------------------
def patch_central_graph_builder(builder, index_dict):
    """
    Patch the existing CentralGraphBuilder to prefer offline one-hop.
    Fallback to online API if concept not in index.
    """
    import types

    def _one_hop_mixed(self, concept: str) -> List[Tuple[str, str]]:
        offline = _one_hop_offline(concept, index_dict)
        if offline:
            return offline
        # fallback to original API method
        return CentralGraphBuilder._one_hop(self, concept)

    builder._one_hop = types.MethodType(_one_hop_mixed, builder)
    print("[INFO] CentralGraphBuilder patched: using offline first, API fallback.")
    return builder

# -----------------------------
# 4. Demo
# -----------------------------
if __name__ == "__main__":
    from step1 import CentralGraphBuilder, extract_central_graph  # 你的原始文件

    # building the ConceptNet index
    index = build_conceptnet_index("/people/yixing/Sense2Say/knowledgeGraph/conceptnet-assertions-5.7.0.csv.gz", max_neighbors=5)

    # initiated Builder
    builder = CentralGraphBuilder(max_neighbors=3, limit_nodes=50)
    builder = patch_central_graph_builder(builder, index)

    dialogue = [
        "I just got elected to be the President of the club.",
        "Wow, that's amazing. What is your role?",
        "I provide financial support to the members.",
    ]
    # dialogue = ["chat based on knowledge is the future"]
    G, explicit = builder.build_graph(dialogue)

    print(f"Nodes ({len(G)}):")
    for n in list(G.nodes)[:30]:
        print("  -", n)
    print("Edges:")
    for u, v, d in list(G.edges(data=True))[:30]:
        print(f"  {u} ─[{d['label']}]→ {v}")
