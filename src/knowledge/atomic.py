from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CACHE_PATH = _PROJECT_ROOT / "outputs" / "cache" / "atomic_index.pkl"

SOCIAL_RELATIONS = ["xIntent", "xReact", "xNeed", "xWant", "xAttr"]
CAUSAL_RELATIONS = ["Causes", "xReason", "xEffect", "HinderedBy"]

_SUBTYPE_RELATIONS = {
    "social": set(SOCIAL_RELATIONS),
    "causal": set(CAUSAL_RELATIONS),
}


class ATOMICRetriever:
    """
    Retrieves commonsense knowledge from the ATOMIC dataset.

    Loads the ATOMIC dataset from HuggingFace (allenai/atomic), builds a
    sentence-transformer index over head events, and caches it as a pickle.
    """

    def __init__(self, split: str = "train[:100000]", top_k: int = 20, threshold: float = 0.45):
        self.split = split
        self.top_k = top_k
        self.threshold = threshold
        self._heads: List[str] = []
        self._relations: List[str] = []
        self._tails: List[str] = []
        self._embeddings = None
        self._model = None
        self._loaded = False

    def _load(self):
        if self._loaded:
            return

        if _CACHE_PATH.exists():
            logger.info("[ATOMIC] Loading index from cache: %s", _CACHE_PATH)
            with open(_CACHE_PATH, "rb") as f:
                cache = pickle.load(f)
            self._heads = cache["heads"]
            self._relations = cache["relations"]
            self._tails = cache["tails"]
            self._embeddings = cache["embeddings"]
            self._loaded = True
            return

        logger.info("[ATOMIC] Building index from HuggingFace dataset (split=%s)…", self.split)
        try:
            from datasets import load_dataset
            from sentence_transformers import SentenceTransformer
            import numpy as np
        except ImportError as e:
            logger.warning("[ATOMIC] Missing dependency: %s. Returning empty results.", e)
            self._loaded = True
            return

        try:
            dataset = load_dataset("allenai/atomic", split=self.split, trust_remote_code=True)
        except Exception as e:
            logger.warning("[ATOMIC] Failed to load dataset: %s. Returning empty results.", e)
            self._loaded = True
            return

        heads = []
        relations = []
        tails = []

        # ATOMIC schema: each row has an "event" field and separate columns per relation
        # e.g. row["xNeed"] = ["have a car", ...], row["xEffect"] = ["car is clean", ...]
        _ALL_RELATIONS = ["xIntent", "xNeed", "xEffect", "xWant", "xAttr", "xReact",
                          "oEffect", "oWant", "oReact"]
        for row in dataset:
            event = row.get("event", "")
            if not event:
                continue
            for rel in _ALL_RELATIONS:
                tail_list = row.get(rel, [])
                if not isinstance(tail_list, list):
                    tail_list = [tail_list] if tail_list else []
                for tail in tail_list:
                    tail = str(tail).strip()
                    if tail and tail.lower() not in ("none", ""):
                        heads.append(event)
                        relations.append(rel)
                        tails.append(tail)

        if not heads:
            logger.warning("[ATOMIC] No entries loaded. Returning empty results.")
            self._loaded = True
            return

        logger.info("[ATOMIC] Encoding %d head events…", len(heads))
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(heads, batch_size=512, show_progress_bar=True, convert_to_numpy=True)

        self._heads = heads
        self._relations = relations
        self._tails = tails
        self._embeddings = embeddings
        self._model = model

        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_CACHE_PATH, "wb") as f:
            pickle.dump({
                "heads": heads,
                "relations": relations,
                "tails": tails,
                "embeddings": embeddings,
            }, f)
        logger.info("[ATOMIC] Index cached to %s", _CACHE_PATH)
        self._loaded = True

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer("all-MiniLM-L6-v2")
            except ImportError:
                return None
        return self._model

    def retrieve(self, queries: List[str], subtype: str) -> List[str]:
        """
        Retrieve ATOMIC triples relevant to the given queries.

        Args:
            queries: list of query strings
            subtype: 'social' or 'causal' — determines which relations to filter by

        Returns:
            List of triple strings: "head ─[relation]→ tail"
        """
        self._load()

        if not self._heads or self._embeddings is None:
            return []

        allowed_relations = _SUBTYPE_RELATIONS.get(subtype, set(SOCIAL_RELATIONS) | set(CAUSAL_RELATIONS))

        try:
            import numpy as np
        except ImportError:
            logger.warning("[ATOMIC] numpy not available.")
            return []

        model = self._get_model()
        if model is None:
            return []

        query_embeddings = model.encode(queries, convert_to_numpy=True)
        # Compute cosine similarities: (num_queries, num_entries)
        norms_q = np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-9
        norms_e = np.linalg.norm(self._embeddings, axis=1, keepdims=True) + 1e-9
        q_normed = query_embeddings / norms_q
        e_normed = self._embeddings / norms_e
        sims = q_normed @ e_normed.T  # (num_queries, num_entries)

        # Max similarity across queries for each entry
        max_sims = sims.max(axis=0)

        # Filter by threshold and allowed relations, then sort by score
        candidates = []
        for idx, score in enumerate(max_sims):
            if score >= self.threshold and self._relations[idx] in allowed_relations:
                candidates.append((score, idx))

        candidates.sort(key=lambda x: x[0], reverse=True)

        results = []
        seen = set()
        for score, idx in candidates[:self.top_k]:
            head = self._heads[idx]
            rel = self._relations[idx]
            tail = self._tails[idx]
            triple = f"{head} ─[{rel}]→ {tail}"
            if triple not in seen:
                results.append(triple)
                seen.add(triple)

        return results


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_singleton: ATOMICRetriever | None = None


def _get_retriever(split: str = "train[:100000]", top_k: int = 20, threshold: float = 0.45) -> ATOMICRetriever:
    global _singleton
    if _singleton is None:
        _singleton = ATOMICRetriever(split=split, top_k=top_k, threshold=threshold)
    return _singleton


def retrieve_atomic(
    queries: List[str],
    subtype: str,
    top_k: int = 20,
    threshold: float = 0.45,
    split: str = "train[:100000]",
) -> List[str]:
    """
    Module-level retrieval function for ATOMIC knowledge.

    Args:
        queries: list of query strings
        subtype: 'social' or 'causal'
        top_k: maximum number of results to return
        threshold: minimum cosine similarity score
        split: HuggingFace dataset split to load

    Returns:
        List of triple strings: "head ─[relation]→ tail"
    """
    retriever = _get_retriever(split=split, top_k=top_k, threshold=threshold)
    return retriever.retrieve(queries, subtype)
