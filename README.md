# Fault Cause Identification across Manufacturing Lines through Ontology-Guided and Process-Aware FMEA Graph Learning with LLMs

This repository provides a reference implementation for the paper:

**Fault Cause Identification across Manufacturing Lines through Ontology-Guided and Process-Aware FMEA Graph Learning with LLMs**

Due to confidentiality restrictions, the original industrial FMEA datasets cannot be released.  
This repository instead includes anonymised sample data, ontology schema files, and executable scripts to reproduce the proposed pipeline.

---

## Overview

This work proposes a framework that enables reuse of FMEA knowledge across manufacturing lines by combining:

- Ontology-guided LLM-based information extraction
- Knowledge graph construction from FMEA and process relations
- Graph neural network reasoning for fault cause identification

---

## Pipeline

The full pipeline consists of:

1. **Slot Extraction**
   - Extract Action / State / Object (Component, Parameter) from FMEA text using LLM
   - Normalize extracted terms into ontology identifiers

2. **Knowledge Graph Construction**
   - Build a unified graph from:
     - Ontology hierarchy (`is_a`)
     - FMEA relations (`has_action`, `has_state`, etc.)
     - Process relations (`happens_At`, `precedes`)
     - Failure causality (`has_Cause`)

3. **Graph Learning**
   - Train an R-GCN model for `has_Cause` link prediction
   - Incorporate process-order bias via `precedes` relations

4. **Inference**
   - Given a new failure description and function sequence
   - Construct a query subgraph
   - Rank candidate causes

---

## Repository structure

```text
.
├── data/sample/        # anonymised sample input data
├── ontology/           # ontology schema files (JSON)
├── prompts/            # LLM prompt templates
├── query/              # example query JSON files
├── src/                # implementation
│   ├── slot_extraction.py
│   ├── build_kg.py
│   ├── query_builder.py
│   ├── train_rgcn.py
│   ├── predict.py
│   └── utils.py
├── dataset/            # generated KG files (ignored by git)
├── runs/               # trained models (ignored by git)
└── docs/               # documentation
```

## Installation

Install dependencies using uv:

```bash
uv sync
```

## Environment setup

If you use LLM-based extraction or OpenAI embeddings:

```bash
export OPENAI_API_KEY=your_api_key
```

## Usage

### 1. (Optional) Slot extraction

```bash
python src/slot_extraction.py \
  --input-dir data/sample \
  --output dataset/slot_extract_normalized.csv
```

### 2. Build knowledge graph

```bash
python src/build_kg.py \
  --input-dir data/sample \
  --slot dataset/slot_extract_normalized.csv \
  --output-dir dataset
```

Outputs:

- `kg_nodes.csv`
- `kg_edges.csv`
- `kg.csv`
- `entity_type.csv`

### 3. Train R-GCN model

```bash
python src/train_rgcn.py \
  --nodes dataset/kg_nodes.csv \
  --edges dataset/kg_edges.csv \
  --epochs 50 \
  --embed-provider hash
```

### Model configuration

The released implementation corresponds to the concept + flow setting described in the paper:

- Full ontology-based relations are used
- Process-order bias (precedes) is incorporated
- R-GCN + ComplEx scoring is used for link prediction

### 4. Build query (optional)

```bash
python src/query_builder.py \
  --nodes dataset/kg_nodes.csv \
  --output query/example.json
```

### 5. Run inference (cause ranking)

```bash
python src/predict.py \
  --nodes dataset/kg_nodes.csv \
  --edges dataset/kg_edges.csv \
  --model runs/rgcn_has_cause/model.pt \
  --query query/chip_misalignment.json \
  --topk 10
```

## Data

- The data in data/sample/ are synthetic examples
- They are provided only to demonstrate:
  - input format
  - execution flow
  - reproducibility of the pipeline

## Notes on reproducibility

- The released code is a minimal reference implementation
- Some experimental configurations used during development are omitted
- The focus is on reproducing:
  - the pipeline structure
  - the model behaviour
  - the reasoning mechanism

## Citation

Citation information will be added after publication.
