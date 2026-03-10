from __future__ import annotations

import logging
import time
from typing import List

import requests

logger = logging.getLogger(__name__)

_WIKIDATA_API = "https://www.wikidata.org/w/api.php"

# Temporal/factual properties to extract
_PROPERTY_LABELS = {
    "P31":  "instance_of",
    "P279": "subclass_of",
    "P527": "has_part",
    "P361": "part_of",
    "P155": "follows",
    "P156": "followed_by",
}

_REQUEST_DELAY = 1.0  # seconds between requests to respect rate limits
_TIMEOUT = 10  # seconds per HTTP request


def _search_entity(concept: str) -> str | None:
    """Search for a Wikidata entity ID by concept string. Returns QID or None."""
    params = {
        "action": "wbsearchentities",
        "search": concept,
        "language": "en",
        "format": "json",
        "limit": 1,
    }
    try:
        resp = requests.get(_WIKIDATA_API, params=params, timeout=_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("search", [])
        if results:
            return results[0]["id"]
    except Exception as e:
        logger.debug("[Wikidata] Search failed for '%s': %s", concept, e)
    return None


def _get_entity_facts(qid: str, concept: str, max_per_concept: int) -> List[str]:
    """Fetch entity properties and return formatted triple strings."""
    params = {
        "action": "wbgetentities",
        "ids": qid,
        "props": "claims|labels",
        "languages": "en",
        "format": "json",
    }
    try:
        resp = requests.get(_WIKIDATA_API, params=params, timeout=_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.debug("[Wikidata] Get entity failed for '%s' (%s): %s", concept, qid, e)
        return []

    entity = data.get("entities", {}).get(qid, {})
    claims = entity.get("claims", {})

    triples = []
    for pid, label in _PROPERTY_LABELS.items():
        if pid not in claims:
            continue
        for claim in claims[pid][:max_per_concept]:
            try:
                snak = claim.get("mainsnak", {})
                if snak.get("snaktype") != "value":
                    continue
                datavalue = snak.get("datavalue", {})
                dtype = datavalue.get("type", "")
                if dtype == "wikibase-entityid":
                    target_qid = datavalue["value"]["id"]
                    # Resolve target label
                    target_label = _resolve_label(target_qid)
                    if target_label:
                        triple = f"{concept} ─[{label}]→ {target_label}"
                        triples.append(triple)
                elif dtype == "string":
                    val = datavalue.get("value", "")
                    if val:
                        triple = f"{concept} ─[{label}]→ {val}"
                        triples.append(triple)
                elif dtype == "time":
                    val = datavalue.get("value", {}).get("time", "")
                    if val:
                        triple = f"{concept} ─[{label}]→ {val}"
                        triples.append(triple)
            except (KeyError, TypeError):
                continue

        if len(triples) >= max_per_concept:
            break

    return triples[:max_per_concept]


def _resolve_label(qid: str) -> str | None:
    """Resolve a QID to its English label. Returns None on failure."""
    params = {
        "action": "wbgetentities",
        "ids": qid,
        "props": "labels",
        "languages": "en",
        "format": "json",
    }
    try:
        resp = requests.get(_WIKIDATA_API, params=params, timeout=_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        entity = data.get("entities", {}).get(qid, {})
        labels = entity.get("labels", {})
        en_label = labels.get("en", {}).get("value")
        return en_label
    except Exception:
        return None


def retrieve_wikidata(concepts: List[str], max_per_concept: int = 5) -> List[str]:
    """
    Retrieve temporal/factual knowledge from Wikidata for the given concepts.

    For each concept:
      1. Search for the entity via wbsearchentities
      2. Get entity properties via wbgetentities
      3. Extract temporal/structural properties and format as triples

    Args:
        concepts: list of concept strings to look up
        max_per_concept: maximum number of triples per concept

    Returns:
        List of triple strings: "concept ─[property]→ value"
        Returns [] on network failure.
    """
    results = []
    seen = set()

    for i, concept in enumerate(concepts):
        if i > 0:
            time.sleep(_REQUEST_DELAY)

        qid = _search_entity(concept)
        if not qid:
            continue

        time.sleep(_REQUEST_DELAY)
        triples = _get_entity_facts(qid, concept, max_per_concept)

        for triple in triples:
            if triple not in seen:
                results.append(triple)
                seen.add(triple)

    return results
