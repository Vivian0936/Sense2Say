# Sense2Say

**Commonsense-augmented dialogue system with demand-guided knowledge retrieval.**

---

## Motivation

Consider this question:

> *"My car wash is only 500 meters away. Should I walk or drive?"*

A typical LLM answers confidently:

> *"Only 500m? Walk — it's just 5–7 minutes and you avoid the hassle of parking."*

The answer sounds reasonable. But it's wrong. **To get a car wash, you need to bring your car.** Walking is not an option. The LLM failed not because it lacks language ability, but because it missed a structural commonsense fact:

```
car_wash  ─[HasPrerequisite]→  car_is_present
```

This kind of knowledge — procedural, relational, implicit — is exactly what structured knowledge graphs like ConceptNet encode. The challenge is not whether to use external knowledge, but **how to retrieve it without polluting the reasoning process**.

Most retrieval-augmented approaches extract knowledge broadly and then ask the LLM to filter it down. By that point, the signal is buried in noise. **Sense2Say takes the opposite approach: let the LLM identify its own knowledge gaps first, then retrieve precisely what it needs.**

---

## Architecture

```
                      Dialogue Input
                            │
              ┌─────────────┴─────────────┐
              │ (parallel)                │ (parallel)
              ▼                           ▼
┌─────────────────────────┐ ┌─────────────────────────────┐
│  LLM Call 1             │ │  LLM Call 2                 │
│  Query Analysis         │ │  Topic Planning             │
│                         │ │                             │
│  · Explicit queries     │ │  · Maintain topics          │
│  · Implicit queries     │ │  · Extend topics            │
└────────────┬────────────┘ └──────────────┬──────────────┘
             └──────────────┬──────────────┘
                            │
                            ▼
          ┌─────────────────────────────────────┐
          │  LLM Call 3 · Knowledge Router      │
          │                                     │
          │  Given queries + topics, selects    │
          │  which knowledge type(s) to invoke: │
          │                                     │
          │  □ physical  → ConceptNet           │
          │  □ social    → ATOMIC               │
          │  □ causal    → ATOMIC               │
          │  □ temporal  → ConceptNet + Wikidata│
          │  □ spatial   → VisualGenome         │
          └─────────────────┬───────────────────┘
                            │
                            ▼
          ┌─────────────────────────────────────┐
          │  Multi-source Retrieval             │
          │                                     │
          │  ConceptNet ──┐                     │
          │  ATOMIC ──────┼──→  raw fact pool   │
          │               │     K^F + K^UF      │
          └─────────────────┬───────────────────┘
                            │
                            ▼
          ┌─────────────────────────────────────┐
          │  LLM Call 4 · Fact Filtering        │
          │                                     │
          │  · Yes → K^S (selected facts)       │
          │  · No  → refine queries, retry ≤ 2× │
          └─────────────────┬───────────────────┘
                            │
                            ▼
          ┌─────────────────────────────────────┐
          │  LLM Call 5 · Commonsense Reasoning │
          │                                     │
          │  Dialogue + K^S → chain-of-thought  │
          │  → explicit Conclusion              │
          │                                     │
          │  Prevents surface heuristics from   │
          │  overriding hard-constraint facts.  │
          └─────────────────┬───────────────────┘
                            │
                            ▼
          ┌─────────────────────────────────────┐
          │  LLM Call 6 · Response Generation   │
          │                                     │
          │  Dialogue + Conclusion + K^S  →  R  │
          └─────────────────────────────────────┘
```

### Knowledge source routing

The Knowledge Router (LLM Call 3) selects one or more source types based on the nature of the queries and topics:

| Subtype | Sources | Relations | Best for |
|---------|---------|-----------|----------|
| **physical** | ConceptNet | `usedFor`, `madeOf`, `hasProperty` | Object properties, material composition, functional use |
| **social** | ATOMIC | `xIntent`, `xReact`, `xNeed` | Emotions, motivations, social norms |
| **causal** | ATOMIC | `causes`, `xReason` | If–then reasoning, cause and effect |
| **temporal** | ConceptNet + Wikidata | event ordering, time relations | Action sequences, before/after reasoning |
| **spatial** | VisualGenome | `on`, `near`, `inside` | Physical layout, spatial relationships between objects |

```python
if subtype == 'causal':   → ATOMIC     (causes, xReason)
if subtype == 'social':   → ATOMIC     (xIntent, xReact, xNeed)
if subtype == 'physical': → ConceptNet (usedFor, madeOf, hasProperty)
if subtype == 'temporal': → ConceptNet + Wikidata
if subtype == 'spatial':  → VisualGenome (on, near, inside)
```

**Example routing decisions:**
- *"Should I walk or drive to the car wash?"* → **physical** (car wash `usedFor` cleaning car, `hasProperty` requires vehicle)
- *"My friend seems upset after what I said"* → **social** (xReact, xNeed)
- *"I dropped my phone in water"* → **causal** (water causes damage)
- *"I need to cook dinner before guests arrive"* → **temporal** (event ordering)
- *"Where should I put the vase on the table?"* → **spatial** (on, near)

### Key design decisions

| Decision | Rationale |
|----------|-----------|
| Query Analysis and Topic Planning run in parallel | The two tasks are independent; parallelising them reduces latency |
| Always route through Knowledge Router | Every dialogue goes through knowledge retrieval — the router decides *what* to fetch, not *whether* to fetch |
| Explicit Knowledge Router call | LLM selects source types based on dialogue semantics rather than always querying all sources |
| Multi-source retrieval (ConceptNet / ATOMIC / Wikidata / VisualGenome) | Each source covers a different knowledge dimension; the router ensures only relevant ones are queried |
| K^F + K^UF split | K^F targets identified concepts directly; K^UF explores 1-hop neighbours for unforeseen but relevant facts |
| Iterative refinement (max 2×) | If Fact Filtering rejects all retrieved facts, refines queries and retries rather than passing noise downstream |
| Explicit Reasoning step before Response Generation | Derives a hard logical conclusion from K^S before generation; prevents surface heuristics (e.g. "short distance → walk") from overriding hard-constraint facts (e.g. "car wash requires car present") |

---

## Project Structure

```
Sense2Say/
├── data/
│   └── dialogues.json                    # 100 input conversations
│
├── src/
│   ├── reasoning/
│   │   ├── query_analyzer.py             # LLM Call 1: explicit + implicit query extraction
│   │   ├── topic_planner.py              # LLM Call 2: maintain + extend topic planning
│   │   ├── knowledge_router.py           # LLM Call 3: route to physical/social/causal/temporal sources
│   │   ├── fact_evaluator.py             # LLM Call 4: fact filtering + query refinement loop
│   │   ├── reasoner.py                   # LLM Call 5: chain-of-thought reasoning → explicit conclusion
│   │   └── response_generator.py         # LLM Call 6: response generation from conclusion + K^S
│   ├── knowledge/
│   │   ├── conceptnet.py                 # Physical + causal retrieval (K^F + K^UF)
│   │   └── atomic.py                     # Social + causal + temporal retrieval
│   ├── models/
│   │   └── llm.py                        # Mistral-7B loader (shared across all LLM calls)
│   └── utils/
│
├── configs/
│   └── pipeline_config.yaml              # All thresholds and model parameters
│
├── prompts/
│   ├── query_analysis.txt                # Few-shot examples for LLM Call 1
│   ├── topic_planning.txt                # Few-shot examples for LLM Call 2
│   ├── knowledge_routing.txt             # Few-shot examples for LLM Call 3
│   ├── fact_evaluation.txt               # Few-shot examples for LLM Call 4
│   ├── reasoning.txt                     # Few-shot examples for LLM Call 5
│   └── response_generation.txt           # Few-shot examples for LLM Call 6
│
├── evaluation/
│   ├── metrics.py                        # Pairwise LLM evaluation
│   ├── postprocessing.py
│   └── results/
│
├── outputs/
│   ├── responses/                        # Final generated responses
│   └── cache/
│       ├── conceptnet_index.pkl          # Pre-built ConceptNet lookup index
│       └── atomic_index.pkl              # Pre-built ATOMIC lookup index
│
├── pipeline.py                           # Main entry point
├── baseline_mistral_basic.py             # Vanilla Mistral baseline (no augmentation)
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

Requires a GPU with at least 24GB VRAM for Mistral-7B (tested on NVIDIA A6000 48GB).

---

## Running the Pipeline

```bash
# Full pipeline (all 4 steps)
python pipeline.py

# Individual steps
python pipeline.py --steps 1        # Demand analysis only
python pipeline.py --steps 1 2 3    # Through fact evaluation
```

The model is loaded once and shared across all steps. Intermediate outputs are held in memory; only final responses are written to disk.

---

## Baseline

Vanilla Mistral-7B with no knowledge augmentation:

```bash
python baseline_mistral_basic.py
```

---

## Evaluation

Pairwise comparison using an LLM judge across four dimensions: naturalness, engagingness, specificity, overall quality.

```bash
python evaluation/postprocessing.py   # flatten outputs
python evaluation/metrics.py          # run pairwise evaluation
```

Results are saved to `evaluation/results/`.

---

## Configuration

```yaml
# configs/pipeline_config.yaml

demand_analysis:
  gap_score_threshold: 0.4      # Below this → skip retrieval

conceptnet:
  max_neighbors: 3
  limit_nodes: 50

retrieval:
  max_iterations: 2             # Max retry loops if facts are insufficient
  min_useful_facts: 2           # Threshold for "facts are enough"

response_generation:
  temperature: 0.7
  max_new_tokens: 256
```
