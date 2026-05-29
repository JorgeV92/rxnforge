# uspto-reaction-gnn

`uspto-reaction-gnn` is a PyTorch Geometric research project for representing
organic chemical reactions as molecular graphs. It uses USPTO reaction data,
RDKit-based molecular featurization, graph neural network encoders, and a
baseline product-fingerprint prediction task. The project includes a
reproducible data pipeline, optional PostgreSQL storage, training scripts,
tests, and a roadmap toward graph-to-graph reaction prediction.

## Motivation

Chemical reactions are naturally structured objects: atoms, bonds, reagents,
and products form graph-like inputs and outputs. This repository starts with a
practical MVP before moving toward more advanced reaction modeling:

Given reactant molecular graph(s), predict the product Morgan fingerprint.

This keeps the first training loop simple while still exercising the core
pipeline used in larger reaction outcome modeling systems:

- USPTO reaction data loading
- RDKit reaction SMILES parsing and canonicalization
- PyTorch Geometric graph construction
- GNN encoders over disconnected reactant graphs
- Product fingerprint prediction with BCE loss
- Optional PostgreSQL storage for reaction metadata

## Repository Layout

```text
uspto-reaction-gnn/
├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│   └── pyg/
├── scripts/
├── src/reaction_gnn/
│   ├── data/
│   ├── db/
│   ├── models/
│   └── training/
└── tests/
```

Raw USPTO data and generated graph tensors are intentionally ignored by Git.
Only `.gitkeep` files are committed under `data/`.

## Setup

```bash
git clone https://github.com/<my-username>/uspto-reaction-gnn.git
cd uspto-reaction-gnn

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

PyTorch and PyTorch Geometric installation can vary by platform and CUDA
version. If the default `pip install` path does not match your machine, install
the correct PyTorch build first, then install the remaining requirements.

## MVP Workflow

Download a small USPTO subset:

```bash
python scripts/download_data.py --limit 10000
```

Build PyTorch Geometric graph objects:

```bash
python scripts/build_graph_dataset.py --limit 10000
```

Train the baseline GNN:

```bash
python scripts/train_baseline.py --config configs/baseline.yaml
```

Equivalent CLI commands are available after `pip install -e .`:

```bash
reaction-gnn download --limit 10000
reaction-gnn build-graphs --limit 10000
reaction-gnn train --config configs/baseline.yaml
reaction-gnn evaluate --checkpoint checkpoints/best.pt
```

## Data Notes

The project uses PyTDC to load the USPTO reaction dataset:

```python
from tdc.generation import Reaction

data = Reaction(name="USPTO")
split = data.get_split()
```

Downloaded splits are saved under `data/raw/`. Processed graph tensors are saved
under `data/pyg/`. These files can become large and should not be committed.

## Modeling Task

The first baseline task is product fingerprint prediction:

1. Parse reaction SMILES into reactants and products.
2. Merge multiple reactant molecules into one disconnected graph.
3. Encode the reactant graph with a GCN, GIN, or GAT-style model.
4. Predict a fixed-size Morgan fingerprint for the product molecules.
5. Train with binary cross entropy over fingerprint bits.

Reported metrics include:

- binary cross entropy
- bit accuracy
- Tanimoto similarity between predicted and target fingerprints

## Optional PostgreSQL

PostgreSQL is optional. The core PyTorch Geometric pipeline works without it.

Start the database:

```bash
docker compose up -d postgres
```

Load downloaded USPTO metadata:

```bash
python -m reaction_gnn.db.load_to_postgres --split train --limit 10000
```

The default database URL is:

```text
postgresql+psycopg://reaction_gnn:reaction_gnn@localhost:5432/reaction_gnn
```

Override it with:

```bash
export DATABASE_URL="postgresql+psycopg://user:password@localhost:5432/dbname"
```

## Code Quality

```bash
make format
make lint
make test
```

## Resume Summary

Built a research-style molecular machine learning pipeline for USPTO reaction
modeling using RDKit, PyTorch Geometric, graph neural networks, and optional
PostgreSQL metadata storage. The project implements reaction SMILES parsing,
graph featurization, reusable PyG datasets, baseline GNN models, training and
evaluation scripts, and a roadmap toward graph-to-graph reaction prediction.

## Roadmap

- MVP: product fingerprint prediction from reactant graphs
- Next: reaction classification
- Next: graph-to-graph product generation
- Next: retrosynthesis prediction
- Next: attention/transformer GNN over atom-mapped reactions
- Next: large-scale training with on-disk graph datasets
- Next: experiment tracking with MLflow or Weights & Biases
