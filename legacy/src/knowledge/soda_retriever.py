# -*- coding: utf-8 -*-
"""
SODA RAG — Head-only retrieval with score filter ≥ 0.35
======================================================
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

# --------------------------------------------------
THRESHOLD = 0.35   # Cosine similarity threshold for filtering results, should be raise to 0.40 later
# --------------------------------------------------

__all__ = ["SODARetriever"]


class SODARetriever:
    """Cosine-similarity retriever over SODA *head* strings only."""

    def __init__(
        self,
        top_k: int = 20,
        threshold: float = THRESHOLD,
        split: str = "train[:100000]",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.top_k = top_k
        self.threshold = threshold
        self.model = SentenceTransformer(model_name)
        self._load_corpus(split)
        self._build_index()

    # ------------------------------------------------------------------
    def _load_corpus(self, split: str):
        ds = load_dataset("allenai/soda", split=split)
        self.heads = list(ds["head"])
        self.rels = list(ds["relation"])
        self.tails = list(ds["tail"])

        print(f"[SODA] Encoding {len(self.heads):,} heads …")
        self.embeddings = self.model.encode(
            self.heads,
            batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

    # ------------------------------------------------------------------
    def _build_index(self):
        print("[SODA] Building brute-force cosine index …")
        self.nbrs = NearestNeighbors(metric="cosine", algorithm="brute")
        self.nbrs.fit(self.embeddings)

    # ------------------------------------------------------------------
    def search(self, query: str, k: int | None = None) -> List[Dict]:
        if k is None:
            k = self.top_k
        q_vec = self.model.encode([query], normalize_embeddings=True)
        dist, idx = self.nbrs.kneighbors(q_vec, n_neighbors=k)
        sim = 1 - dist[0]
        hits = [
            {
                "score": float(sim[i]),
                "head": self.heads[j],
                "relation": self.rels[j],
                "tail": self.tails[j],
            }
            for i, j in enumerate(idx[0])
            if sim[i] >= self.threshold  # Filter by threshold
        ]
        return hits

    def batch_search(self, queries: List[str], k: int | None = None) -> Dict[str, List[Dict]]:
        return {q: self.search(q, k=k) for q in queries}


# ---------------------------------------------------------------------------
# CLI / Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SODA head-only RAG demo")
    parser.add_argument("--query", nargs="*", help="one or more query strings")
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--split", default="train[:100000]", help="HF dataset split spec")
    args = parser.parse_args()

    retriever = SODARetriever(top_k=args.k, split=args.split)

    default_queries = [
        "I just got elected to be the President of the club.",
        "Wow, that's amazing. What is your role?",
        "I provide financial support to the members.",
    ]
    queries = args.query if args.query else default_queries

    results = retriever.batch_search(queries, k=args.k)
    for q in queries:
        print("\n=== Query:", q)
        for hit in results[q]:
            print(f"{hit['score']:.3f}\t{hit['head']} —[{hit['relation']}]→ {hit['tail']}" )

    out_path = Path("soda_hits_heads.json")
    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)
    print(f"\n[SODA] Top-k (≥{THRESHOLD}) saved to {out_path.resolve()}")
