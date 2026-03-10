# -*- coding: utf-8 -*-
"""
Central Graph Builder — offline ConceptNet
==========================================
Reads from the local ConceptNet assertions CSV dump instead of the HTTP API.

Required file (download once):
  https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz

Place it at:  data/conceptnet-assertions-5.7.0.csv.gz
(or override via CentralGraphBuilder.csv_path)

On first run the index is built and cached as a pickle file at:
  outputs/cache/conceptnet_index.pkl
Subsequent runs load the pickle directly (fast).
"""

from __future__ import annotations

import csv
import gzip
import json
import pickle
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import networkx as nx
import spacy

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).parent.parent.parent
_DEFAULT_CSV  = _PROJECT_ROOT / "data" / "conceptnet-assertions-5.7.0.csv.gz"
_INDEX_CACHE  = _PROJECT_ROOT / "outputs" / "cache" / "conceptnet_index.pkl"

# ---------------------------------------------------------------------------
# Relations to keep (same as original API filter)
# ---------------------------------------------------------------------------
_ALLOWED_RELATIONS = {
    # physical
    "/r/UsedFor", "/r/MadeOf", "/r/HasProperty",
    # structural
    "/r/IsA", "/r/PartOf", "/r/CapableOf",
    # causal/temporal
    "/r/HasPrerequisite", "/r/Causes",
    # general
    "/r/AtLocation", "/r/RelatedTo",
    # NOTE: adding relations here requires deleting outputs/cache/conceptnet_index.pkl
    # to trigger a one-time index rebuild from the CSV.
}

GENERIC_WORDS = {
    "approach", "approaches", "bad", "big", "bit", "bits", "bye", "case", "cases", "concept", "concepts",
    "day", "days", "everything", "evening", "example", "examples", "event", "events", "fact", "facts",
    "good", "great", "group", "groups", "hello", "hey", "hi", "high", "hour", "hours", "idea", "ideas",
    "issue", "issues", "kind", "kinds", "little", "long", "lot", "low", "method", "methods", "month", "months",
    "nice", "no", "ok", "okay", "part", "parts", "people", "person", "piece", "pieces", "place", "places",
    "point", "points", "problem", "problems", "process", "processes", "question", "questions", "right",
    "short", "small", "solution", "solutions", "strategy", "strategies", "stuff", "subject", "subjects",
    "system", "systems", "thank", "thanks", "thing", "things", "time", "times", "today", "tomorrow",
    "topic", "topics", "type", "types", "way", "ways", "wrong", "yes", "yesterday", "year", "years"
}

MIN_LEN = 2
MIN_VECTOR_NORM = 1.0

__all__ = ["CentralGraphBuilder", "extract_central_graph", "retrieve_facts"]


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------
def _build_index(csv_path: Path, index_cache: Path, max_stored: int = 50) -> Dict[str, List[Tuple[str, str]]]:
    """
    Build (or load) a concept → [(rel, neighbor), ...] index from the CSV dump.

    max_stored: how many neighbours to keep per concept in the pickle.
    The builder's max_neighbors parameter controls how many are returned at query time.
    """
    if index_cache.exists():
        print(f"[ConceptNet] Loading index from {index_cache} …")
        with open(index_cache, "rb") as f:
            return pickle.load(f)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"ConceptNet CSV not found at {csv_path}\n"
            f"Download from: https://s3.amazonaws.com/conceptnet/downloads/2019/edges/"
            f"conceptnet-assertions-5.7.0.csv.gz\n"
            f"and place it at: {csv_path}"
        )

    print(f"[ConceptNet] Building index from {csv_path} (one-time, may take a few minutes) …")
    temp: Dict[str, List[Tuple[float, str, str]]] = defaultdict(list)

    with gzip.open(csv_path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 5 or not row[0].startswith("/a/"):
                continue
            rel, start, end = row[1], row[2], row[3]
            if rel not in _ALLOWED_RELATIONS:
                continue
            if not (start.startswith("/c/en/") and end.startswith("/c/en/")):
                continue
            try:
                weight = float(json.loads(row[4]).get("weight", 0))
            except Exception:
                weight = 0.0
            if weight < 1:
                continue

            s = start.split("/c/en/")[-1]
            t = end.split("/c/en/")[-1]
            # Skip noisy POS-tagged nodes like "car/n"
            if re.fullmatch(r"[a-z\-]+/[nvarsp]", s) or "/" in s or len(s) <= 1:
                continue
            if re.fullmatch(r"[a-z\-]+/[nvarsp]", t) or "/" in t or len(t) <= 1:
                continue

            temp[s].append((weight, rel, t))
            temp[t].append((weight, rel, s))  # bidirectional

    index: Dict[str, List[Tuple[str, str]]] = {}
    for concept, edges in temp.items():
        edges.sort(key=lambda x: x[0], reverse=True)
        index[concept] = [(rel, t) for _, rel, t in edges[:max_stored]]

    index_cache.parent.mkdir(parents=True, exist_ok=True)
    with open(index_cache, "wb") as f:
        pickle.dump(index, f)
    print(f"[ConceptNet] Index saved to {index_cache}")
    return index


# ---------------------------------------------------------------------------
# Module-level index (loaded once per process)
# ---------------------------------------------------------------------------
_index: Dict[str, List[Tuple[str, str]]] | None = None


def _get_index(csv_path: Path) -> Dict[str, List[Tuple[str, str]]]:
    global _index
    if _index is None:
        _index = _build_index(csv_path, _INDEX_CACHE)
    return _index


# ---------------------------------------------------------------------------
# CentralGraphBuilder
# ---------------------------------------------------------------------------
@dataclass
class CentralGraphBuilder:
    csv_path: Path = _DEFAULT_CSV
    lang_model: str = "en_core_web_md"
    max_neighbors: int = 3
    lowercase: bool = True
    limit_nodes: int | None = None
    fetch_relations_for_adjectives: bool = False
    _nlp: "spacy.language.Language" = field(init=False, repr=False)

    def __post_init__(self):
        self.csv_path = Path(self.csv_path)
        try:
            self._nlp = spacy.load(self.lang_model)
        except OSError:
            from spacy.cli import download
            download(self.lang_model)
            self._nlp = spacy.load(self.lang_model)

    # -------------------- helpers --------------------
    def _norm(self, txt: str) -> str:
        t = txt.lower().strip() if self.lowercase else txt.strip()
        return re.sub(r"\s+", "_", t)

    def _token_ok(self, tok: "spacy.tokens.Token") -> bool:
        if not (tok.pos_ in {"NOUN", "PROPN", "ADJ"} and not tok.is_stop and not tok.is_punct):
            return False
        lemma = tok.lemma_.lower()
        if len(lemma) <= MIN_LEN:
            return False
        if lemma in GENERIC_WORDS:
            return False
        if tok.has_vector and tok.vector_norm < MIN_VECTOR_NORM:
            return False
        return True

    def _one_hop(self, concept: str) -> List[Tuple[str, str]]:
        index = _get_index(self.csv_path)
        return index.get(concept, [])[:self.max_neighbors]

    # -------------------- main API --------------------
    def build_graph(self, utterances: Iterable[str]) -> Tuple[nx.DiGraph, List[str]]:
        # 1) zero-hop concepts + POS
        explicit: List[str] = []
        pos_map: Dict[str, str] = {}
        for utt in utterances:
            doc = self._nlp(utt)
            for tok in doc:
                if self._token_ok(tok):
                    lemma_norm = self._norm(tok.lemma_)
                    if lemma_norm not in explicit:
                        explicit.append(lemma_norm)
                        pos_map[lemma_norm] = tok.pos_

        # ADJ fallback: only fetch neighbors for adjectives when no nouns found
        has_nouny = any(pos_map[c] in {"NOUN", "PROPN"} for c in explicit)
        allow_adj_fallback = not has_nouny

        # 2) one-hop expansion
        node_set: Set[str] = set(explicit)
        for c in list(node_set):
            if pos_map.get(c) == "ADJ" and not allow_adj_fallback:
                continue
            for _, nb in self._one_hop(c):
                node_set.add(nb)
                if self.limit_nodes and len(node_set) >= self.limit_nodes:
                    break
            if self.limit_nodes and len(node_set) >= self.limit_nodes:
                break

        # 3) build graph
        G = nx.DiGraph()
        G.add_nodes_from(node_set)
        for c in node_set:
            if pos_map.get(c) == "ADJ" and not allow_adj_fallback:
                continue
            for rel, nb in self._one_hop(c):
                if nb not in node_set:
                    continue
                if G.has_edge(nb, c) and G[nb][c]["label"] == rel:
                    continue
                if not G.has_edge(c, nb):
                    G.add_edge(c, nb, label=rel)

        return G, explicit


# convenience wrapper (legacy)
def extract_central_graph(dialogue_history: List[str], **kwargs) -> Tuple[nx.DiGraph, List[str]]:
    return CentralGraphBuilder(**kwargs).build_graph(dialogue_history)


# ---------------------------------------------------------------------------
# Demand-guided retrieval (Step 2 in the new pipeline)
# ---------------------------------------------------------------------------
def _normalize_concept(text: str) -> str:
    return re.sub(r"\s+", "_", text.lower().strip())


def _lookup(index: Dict, concept: str, max_neighbors: int) -> List[Tuple[str, str, str]]:
    """Return (head, rel, tail) tuples for a concept string."""
    key = _normalize_concept(concept)
    hits = [(key, rel, nb) for rel, nb in index.get(key, [])[:max_neighbors]]

    # Note: individual-word fallback for multi-word concepts (e.g. "car" from "car_wash")
    # was removed because it produces noisy, off-topic edges. If the compound concept
    # is missing from the index, return empty and let the refined_queries loop handle it.

    return hits


def retrieve_facts(concepts: List[str], max_neighbors: int = 3) -> Dict[str, List[str]]:
    """
    Step 2: Demand-guided ConceptNet retrieval.

    Given concept strings from Demand Analysis (Step 1), returns:
      - "foreseen"   (K^F): triples directly involving the given concepts
      - "unforeseen" (K^UF): 1-hop expansion from K^F tail nodes

    Triple format: "head ─[/r/Relation]→ tail"
    """
    index = _get_index(_DEFAULT_CSV)
    seen: Set[str] = set()

    # --- K^F ---
    k_f: List[str] = []
    k_f_tails: Set[str] = set()

    for concept in concepts:
        for head, rel, tail in _lookup(index, concept, max_neighbors):
            triple = f"{head} ─[{rel}]→ {tail}"
            if triple not in seen:
                k_f.append(triple)
                k_f_tails.add(tail)
                seen.add(triple)

    # --- K^UF: expand from K^F tail nodes ---
    k_uf: List[str] = []
    for tail_node in list(k_f_tails)[:20]:   # cap seed nodes to avoid explosion
        for rel, nb in index.get(tail_node, [])[:max_neighbors]:
            triple = f"{tail_node} ─[{rel}]→ {nb}"
            if triple not in seen:
                k_uf.append(triple)
                seen.add(triple)

    return {"foreseen": k_f[:30], "unforeseen": k_uf[:30]}


# ---------------------------------------------------------------------------
# Subtype-filtered retrieval (used by new multi-source pipeline)
# ---------------------------------------------------------------------------

# Relations relevant to each subtype
_PHYSICAL_RELATIONS = {"/r/UsedFor", "/r/MadeOf", "/r/HasProperty"}
_TEMPORAL_RELATIONS = {"/r/HasPrerequisite", "/r/Causes"}


def retrieve_conceptnet(
    concepts: List[str],
    subtype: str = "physical",
    max_neighbors: int = 3,
) -> List[str]:
    """
    Subtype-filtered ConceptNet retrieval for the multi-source pipeline.

    Wraps retrieve_facts() but filters the returned triples based on subtype:
      - 'physical': keep only UsedFor, MadeOf, HasProperty edges
      - 'temporal': keep only HasPrerequisite, Causes edges
      - other subtypes: return all edges from retrieve_facts

    Args:
        concepts: list of concept strings to look up
        subtype: knowledge subtype determining which relations to keep
        max_neighbors: number of edges to fetch per concept

    Returns:
        Flat list of triple strings: "head ─[relation]→ tail"
    """
    knowledge = retrieve_facts(concepts, max_neighbors)
    all_triples = knowledge["foreseen"] + knowledge["unforeseen"]

    if subtype == "physical":
        filter_set = _PHYSICAL_RELATIONS
    elif subtype == "temporal":
        filter_set = _TEMPORAL_RELATIONS
    else:
        # No filtering for other subtypes — return all edges
        return all_triples

    filtered = []
    for triple in all_triples:
        # Extract relation from "head ─[rel]→ tail"
        import re as _re
        m = _re.search(r"─\[(.+?)\]→", triple)
        if m and m.group(1) in filter_set:
            filtered.append(triple)

    return filtered


if __name__ == "__main__":
    dialogue = [
        "I just got elected to be the President of the club.",
        "Wow, that's amazing. What is your role?",
        "I provide financial support to the members.",
    ]
    G, explicit = extract_central_graph(dialogue, max_neighbors=3, limit_nodes=50)

    print(f"Nodes ({len(G)}):")
    for n in list(G.nodes)[:30]:
        print("  -", n)
    print("Edges:")
    for u, v, d in list(G.edges(data=True))[:30]:
        print(f"  {u} ─[{d['label']}]→ {v}")
