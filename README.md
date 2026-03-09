# Sense2Say
Commonsense-augmented dialogue system with explicit reasoning.

Builds an explicit reasoning graph from ConceptNet and SODA, then uses Mistral-7B to refine concepts, select inferences, and generate commonsense-grounded responses.

---

## Project Structure

```
Sense2Say/
├── data/                              # Raw input data (read-only)
│   ├── dialogues.json                 # Input dialogues (100 conversations)
│   ├── prompt_examples_block.txt      # Few-shot examples for concept refinement
│   └── prompt_examples.json
│
├── src/                               # All source packages
│   ├── knowledge/
│   │   ├── conceptnet.py              # ConceptNet graph construction + disk cache
│   │   └── soda_retriever.py          # SODA dataset RAG retrieval
│   ├── reasoning/
│   │   ├── concept_refiner.py         # LLM-based concept refinement (Step 2)
│   │   ├── graph_merger.py            # Merge ConceptNet + SODA inferences (Step 4)
│   │   ├── inference_selector.py      # LLM-based inference selection (Step 5)
│   │   └── response_generator.py      # Final response generation (Step 6)
│   ├── models/
│   │   └── llm.py                     # Unified Mistral-7B model loader
│   └── utils/
│       └── embeddings.py              # SentenceTransformer singleton wrapper
│
├── configs/
│   └── pipeline_config.yaml           # All hyperparameters and thresholds
│
├── prompts/
│   ├── select_few_shots.txt           # Few-shot examples for inference selection
│   └── generate_few_shots.txt         # Few-shot examples for response generation
│
├── evaluation/
│   ├── metrics.py                     # GPT-4o pairwise evaluation (A vs B)
│   ├── postprocessing.py              # Flatten step6 outputs for evaluation
│   └── results/                       # GPT-4o judgment JSONs
│       ├── A_baseline_B_Convo.json
│       ├── A_baseline_B_Mine.json
│       └── A_Convo_B_Mine.json
│
├── outputs/                           # All generated content (git-ignored)
│   ├── intermediate/
│   │   ├── step1/                     # ConceptNet graphs
│   │   ├── step2/                     # Refined concepts
│   │   ├── step3/                     # SODA retrieval hits
│   │   ├── step4/                     # Merged inference graphs
│   │   ├── step5/                     # Selected inference edges
│   │   └── step6/                     # Generated responses
│   ├── responses/                     # Final responses (baseline + system)
│   └── cache/
│       └── conceptnet_cache.json      # Auto-populated ConceptNet cache
│
├── legacy/                            # Legacy code (archived, not used)
│   ├── steps/
│   ├── modeling/
│   └── prev_test/
│
├── pipeline.py                        # Main entry point
├── baseline_mistral_basic.py          # Vanilla Mistral baseline (no augmentation)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

---

## Running the Pipeline

All commands should be run from the project root (`Sense2Say/`).

### Step 1 — ConceptNet Graph Construction

Extracts concepts from each dialogue and builds a knowledge graph via the ConceptNet API.
Results are cached to `outputs/cache/conceptnet_cache.json` so subsequent runs skip API calls.

```bash
python pipeline.py --steps 1
```

### Step 3 — SODA Retrieval

Downloads 100k entries from the SODA dataset and retrieves the top-k matches for each dialogue turn.
This step is independent of Step 1 and can be run in parallel.

```bash
python pipeline.py --steps 3
```

### Step 2 — Concept Refinement (requires GPU)

Uses Mistral-7B to disambiguate vague concept labels (e.g. `team` → `soccer_team`).

```bash
python pipeline.py --steps 2
```

### Steps 4–6 — Inference Merging, Selection, Response Generation (requires GPU)

```bash
python pipeline.py --steps 4
python pipeline.py --steps 5
python pipeline.py --steps 6
```

### Run Full Pipeline

Default runs all steps in order: `1 3 2 4 5 6`.

```bash
python pipeline.py
```

**Recommended order:** Step 1 → Step 3 → Step 2 → Step 4 → Step 5 → Step 6

> Steps 2, 4, 5, 6 all load Mistral-7B. If GPU memory is limited, uncomment only one step at a time.

---

## Running the Baseline

Vanilla Mistral-7B with no commonsense augmentation. Output saved to `evaluation/results/baseline.json`.

Baseline generation also uses the shared loader in `src/models/llm.py`, and its generation params are configured in `configs/pipeline_config.yaml` under `baseline_generation`.

```bash
python baseline_mistral_basic.py
```

---

## Evaluation

### 1. Flatten step 6 outputs

Merges the 100 individual JSON files from Step 6 into flat lists for evaluation.

```bash
python evaluation/postprocessing.py
```

### 2. Pairwise GPT-4o evaluation

Compares two systems on naturalness, engagingness, specificity, and overall quality.
Set your OpenAI API key in `evaluation/metrics.py` before running.

```bash
python evaluation/metrics.py
```

Results are saved to `evaluation/results/`.

---

## Configuration

All tunable parameters are in `configs/pipeline_config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `soda.top_k` | 20 | Number of SODA hits retrieved per turn |
| `soda.threshold` | 0.35 | Minimum cosine similarity for SODA retrieval |
| `inference.sim_threshold` | 0.55 | Minimum similarity to map SODA head to concept node |
| `conceptnet.max_neighbors` | 3 | Max one-hop neighbours per concept |
| `concept_refinement.temperature` | 0.0 | Sampling temperature for Step 2 concept refinement |
| `inference_selection.temperature` | 0.3 | Sampling temperature for Step 5 inference selection |
| `response_generation.temperature` | 0.7 | Sampling temperature for Step 6 response generation |
| `baseline_generation.temperature` | 0.7 | Sampling temperature for baseline generation |
