from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_DATA_FILE = _PROJECT_ROOT / "data" / "visual_genome_relationships.json"

# Spatial relations to keep (case-insensitive matching)
_SPATIAL_RELATIONS = {
    "on", "near", "inside", "under", "behind", "in front of",
    "next to", "beside", "above", "below", "attached to",
    "hanging from", "sitting on",
}

# Cached dataset (loaded once per process)
_cached_data: list | None = None


def _load_data() -> list:
    global _cached_data
    if _cached_data is not None:
        return _cached_data

    if not _DATA_FILE.exists():
        logger.warning(
            "[VisualGenome] Data file not found at %s. "
            "Download from: https://visualgenome.org/api/v0/api/v0/relationships.json.zip "
            "and place the extracted JSON at: %s",
            _DATA_FILE,
            _DATA_FILE,
        )
        _cached_data = []
        return _cached_data

    logger.info("[VisualGenome] Loading relationships from %s…", _DATA_FILE)
    try:
        with open(_DATA_FILE, "r", encoding="utf-8") as f:
            _cached_data = json.load(f)
        logger.info("[VisualGenome] Loaded %d image relationship records.", len(_cached_data))
    except Exception as e:
        logger.warning("[VisualGenome] Failed to load data file: %s", e)
        _cached_data = []

    return _cached_data


def _is_spatial(predicate: str) -> bool:
    """Return True if the predicate is a spatial relation."""
    pred_lower = predicate.lower().strip()
    return pred_lower in _SPATIAL_RELATIONS


def retrieve_visual_genome(concepts: List[str], max_hits: int = 10) -> List[str]:
    """
    Retrieve spatial relationships from VisualGenome scene graphs.

    Expects pre-downloaded scene graph JSON at:
      data/visual_genome_relationships.json
    Download: https://visualgenome.org/api/v0/api/v0/relationships.json.zip

    Args:
        concepts: list of concept strings to match against subject/object names
        max_hits: maximum number of spatial relationship strings to return

    Returns:
        List of strings: "subject ─[relation]→ object"
        Returns [] if the data file is not found.
    """
    data = _load_data()
    if not data:
        return []

    concept_set = {c.lower().strip() for c in concepts}
    results = []
    seen = set()

    for image_entry in data:
        if len(results) >= max_hits:
            break

        relationships = image_entry.get("relationships", [])
        for rel in relationships:
            if len(results) >= max_hits:
                break

            try:
                predicate = rel.get("predicate", "")
                if not _is_spatial(predicate):
                    continue

                subject = rel.get("subject", {})
                obj = rel.get("object", {})

                subj_name = subject.get("name", subject.get("names", [""])[0] if subject.get("names") else "").lower().strip()
                obj_name = obj.get("name", obj.get("names", [""])[0] if obj.get("names") else "").lower().strip()

                if not subj_name or not obj_name:
                    continue

                # Check if subject or object matches any concept
                subj_match = any(c in subj_name or subj_name in c for c in concept_set)
                obj_match = any(c in obj_name or obj_name in c for c in concept_set)

                if not (subj_match or obj_match):
                    continue

                triple = f"{subj_name} ─[{predicate.lower()}]→ {obj_name}"
                if triple not in seen:
                    results.append(triple)
                    seen.add(triple)

            except (KeyError, IndexError, TypeError):
                continue

    return results
