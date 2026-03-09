# -*- coding: utf-8 -*-
"""
Central Graph Builder — full-mesh among explicit & one-hop*
================================================================
> collect all the zero-hop node +  all their one-hop neighbours,
> Search the words in this set within ConceptNet,
> and build a full mesh among explicit nodes and their one-hop neighbours.
================================================================
> To avoid too many API call, change `limit_nodes`、`max_neighbors` 
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Set, Tuple

import networkx as nx
import requests
import spacy

# ---------------------------------------------------------------------------
# ConceptNet disk cache — avoids redundant HTTP requests across runs
# ---------------------------------------------------------------------------
_CACHE_FILE = Path(__file__).parent.parent / "intermedia_data" / "conceptnet_cache.json"
_cn_cache: dict[str, list] = {}


def _load_cn_cache() -> None:
    global _cn_cache
    if _CACHE_FILE.exists():
        with open(_CACHE_FILE, "r", encoding="utf-8") as f:
            _cn_cache = json.load(f)
        print(f"[ConceptNet cache] Loaded {len(_cn_cache)} entries from {_CACHE_FILE}")


def _save_cn_cache() -> None:
    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(_cn_cache, f, ensure_ascii=False)


_load_cn_cache()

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

__all__ = [
    "CentralGraphBuilder",
    "extract_central_graph",
]


@dataclass
class CentralGraphBuilder:
    lang_model: str = "en_core_web_md"
    conceptnet_endpoint: str = "https://api.conceptnet.io"
    max_neighbors: int = 3
    lowercase: bool = True
    limit_nodes: int | None = None
    fetch_relations_for_adjectives: bool = False  # NEW: 是否为ADJ检索关系
    _nlp: "spacy.language.Language" = field(init=False, repr=False)


    # -------------------- spaCy init --------------------
    def __post_init__(self):
        try:
            self._nlp = spacy.load(self.lang_model)
        except OSError:
            from spacy.cli import download

            download(self.lang_model)
            self._nlp = spacy.load(self.lang_model)

    # -------------------- helpers ----------------------
    def _norm(self, txt: str) -> str:
        t = txt.lower().strip() if self.lowercase else txt.strip()
        return re.sub(r"\s+", "_", t)

    def _token_ok(self, tok: "spacy.tokens.Token") -> bool:
        if not (tok.pos_ in {"NOUN", "PROPN","ADJ"} and not tok.is_stop and not tok.is_punct):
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
        """Return up to max_neighbors (rel, neighbor) pairs for *concept*.

        Results are cached to disk on first fetch so subsequent runs (and
        repeated calls within the same run) skip the HTTP round-trip.
        The cache stores the *full* filtered list; slicing to max_neighbors
        happens at return time so a cached entry can serve any caller.
        """
        if concept not in _cn_cache:
            url = f"{self.conceptnet_endpoint}/c/en/{concept}?offset=0&limit=1000"
            try:
                data = requests.get(url, timeout=4).json()
            except Exception as exc:
                sys.stderr.write(f"[WARN] ConceptNet request failed for {concept!r}: {exc}\n")
                _cn_cache[concept] = []
                _save_cn_cache()
                return []

            out: List[Tuple[str, str]] = []
            for e in data.get("edges", []):
                if e.get("weight", 0) <= 1:
                    continue
                rel = e.get("rel", {}).get("@id", "")
                if not rel.startswith("/r/"):
                    continue

                end = e["end"] if e["start"]["@id"].endswith("/" + concept) else e["start"]
                end_id = end["@id"]

                # Skip non-English or known noisy sources
                if (
                    not end_id.startswith("/c/en/")
                    or any(src in end_id for src in ["/wn/", "/wikt/", "/bn/", "/dbpedia/", "/vnt/"])
                ):
                    continue

                nb = end_id.split("/c/en/")[-1]

                # Filter noisy POS suffixes or non-word nodes like "a/n", "today/r"
                if re.fullmatch(r"[a-z\-]+/[nvarsp]", nb) or "/" in nb or len(nb) <= 1:
                    continue

                out.append((rel, nb))

            _cn_cache[concept] = out
            _save_cn_cache()

        return _cn_cache[concept][: self.max_neighbors]

        # -------------------- main API ---------------------
    def build_graph(self, utterances: Iterable[str]) -> nx.DiGraph:
        # 1) 显式概念 + 记录POS
        explicit: List[str] = []
        pos_map: dict[str, str] = {}
        for utt in utterances:
            doc = self._nlp(utt)
            for tok in doc:
                if self._token_ok(tok):
                    lemma_norm = self._norm(tok.lemma_)
                    if lemma_norm not in explicit:
                        explicit.append(lemma_norm)
                        pos_map[lemma_norm] = tok.pos_

        # ========== NEW: 全ADJ兜底开关 ==========
        has_nouny = any(pos_map[c] in {"NOUN", "PROPN"} for c in explicit)
        allow_adj_fallback = not has_nouny  # 显式节点中没有名词类 → 开启ADJ兜底
        # =====================================

        # 2) one-hop 邻居
        node_set: Set[str] = set(explicit)
        for c in list(node_set):
            is_adj = (pos_map.get(c) == "ADJ")
            # 默认不为ADJ检索；仅当兜底触发时，为显式ADJ检索
            if is_adj and not allow_adj_fallback:
                continue
            for _, nb in self._one_hop(c):
                node_set.add(nb)
                if self.limit_nodes and len(node_set) >= self.limit_nodes:
                    break
            if self.limit_nodes and len(node_set) >= self.limit_nodes:
                break

        # 3) 建图
        G = nx.DiGraph()
        G.add_nodes_from(node_set)

        # 3b) 边构建：同样对ADJ按兜底策略处理
        for c in node_set:
            is_adj = (pos_map.get(c) == "ADJ")
            # 注意：只有显式ADJ才有 pos_map 记录。对新增一跳节点（没POS记录）不会误触兜底。
            if is_adj and not allow_adj_fallback:
                continue
            for rel, nb in self._one_hop(c):
                if nb not in node_set:
                    continue
                if G.has_edge(nb, c) and G[nb][c]["label"] == rel:
                    continue
                if not G.has_edge(c, nb):
                    G.add_edge(c, nb, label=rel)

        return G, explicit


# convenience wrapper
def extract_central_graph(dialogue_history: List[str], **kwargs) -> Tuple[nx.DiGraph, List[str]]:
    return CentralGraphBuilder(**kwargs).build_graph(dialogue_history)


if __name__ == "__main__":
    # dialogue = [
    #     "I just got elected to be the President of the club.",
    #     "Wow, that's amazing. What is your role?",
    #     "I provide financial support to the members.",
    # ]
    dialogue = ["chat based on knowledge is the future"]
    G, explicit = extract_central_graph(dialogue, max_neighbors=3, limit_nodes=50)

    print(f"Nodes ({len(G)}):")
    for n in list(G.nodes)[:30]:
        print("  -", n)
    print("…\nEdges:")
    for u, v, d in list(G.edges(data=True))[:30]:
        print(f"  {u} ─[{d['label']}]→ {v}")
