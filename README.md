# RxnForge

RxnForge is a PyTorch Geometric research project for learning from organic
reaction graphs. It turns USPTO reaction SMILES into reactant molecular graphs,
trains graph neural network baselines, and evaluates how well the model predicts
the product Morgan fingerprint.

The current baseline is intentionally practical:

Given reactant molecular graph(s), predict the product fingerprint.

That task keeps the first training loop small while exercising the same core
pipeline needed for richer reaction outcome models: USPTO loading, RDKit
canonicalization, graph construction, GNN encoding, fingerprint supervision,
and optional reaction metadata storage.

## How RxnForge Works

RxnForge moves a reaction through five stages:

1. A USPTO reaction row is read from PyTDC or a local CSV split.
2. The reaction SMILES is split into reactants and products.
3. RDKit parses each reactant molecule and converts atoms and bonds into graph
   features.
4. Multiple reactant molecules are merged into one disconnected PyTorch
   Geometric graph.
5. A GCN, GIN, or GAT model pools the reactant graph embedding and predicts a
   fixed-size Morgan fingerprint for the product side.

The target is not a generated product molecule yet. It is a binary fingerprint,
so the model learns which product substructure bits should be active. This is a
useful MVP because it gives fast feedback on the data pipeline, graph encoder,
loss, metrics, batching, and checkpointing before moving to graph-to-graph
generation.

## Repository Layout

```text
rxnforge/
├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│   └── pyg/
├── scripts/
├── src/rxnforge/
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
git clone https://github.com/<my-username>/rxnforge.git
cd rxnforge

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

PyTorch and PyTorch Geometric installation can vary by platform and CUDA
version. If the default `pip install` path does not match your machine, install
the correct PyTorch build first, then install the remaining requirements.

## End-to-End Example

Download a small USPTO subset:

```bash
rxnforge download --limit 10000
```

This writes split CSV files to `data/raw/`:

```text
data/raw/train.csv
data/raw/valid.csv
data/raw/test.csv
```

Build graph tensors for all splits:

```bash
rxnforge build-graphs --limit 10000
```

For each reaction, RxnForge builds a PyG `Data` object with:

- `x`: atom features for all reactant atoms
- `edge_index`: directed bond edges
- `edge_attr`: bond features
- `y`: product Morgan fingerprint bits
- `reaction_id`, `reactants_smiles`, and `products_smiles` metadata

Train a GIN baseline from the default config:

```bash
rxnforge train --config configs/baseline.yaml
```

Override a few training options from the CLI:

```bash
rxnforge train \
  --config configs/baseline.yaml \
  --model-type gat \
  --hidden-dim 256 \
  --batch-size 128 \
  --epochs 20 \
  --device auto
```

Training prints metrics each epoch and writes checkpoints under
`checkpoints/`:

```text
checkpoints/latest.pt
checkpoints/best.pt
```

Evaluate the best checkpoint on the test split:

```bash
rxnforge evaluate --checkpoint checkpoints/best.pt --split test
```

Reported metrics include binary cross entropy, bit accuracy, and Tanimoto
similarity between predicted and target fingerprints.

## Python Example

You can also use the featurizer and model directly:

```python
import torch

from rxnforge.data.featurize import reaction_smiles_to_data
from rxnforge.models.gnn import build_model

graph = reaction_smiles_to_data(
    "CCO.O=O>>CC=O.O",
    reaction_id="toy_oxidation",
)

model = build_model(
    "gin",
    in_channels=graph.num_node_features,
    output_dim=graph.y.size(-1),
    hidden_dim=128,
    num_layers=3,
    edge_dim=graph.edge_attr.size(-1),
)

with torch.no_grad():
    logits = model(graph)
    probabilities = torch.sigmoid(logits)

print(graph)
print(probabilities.shape)
```

This example parses a toy reaction, builds the disconnected reactant graph,
runs a GIN encoder over the atom and bond features, pools the graph embedding,
and returns one probability per product fingerprint bit.

## Data Notes

The project uses PyTDC to load the USPTO reaction dataset:

```python
from tdc.generation import Reaction

data = Reaction(name="USPTO")
split = data.get_split()
```

Downloaded splits are saved under `data/raw/`. Processed graph tensors are
saved under `data/pyg/`. These files can become large and should not be
committed.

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
rxnforge load-db --split train --limit 10000
```

The equivalent module command is:

```bash
python -m rxnforge.db.load_to_postgres --split train --limit 10000
```

The default database URL is:

```text
postgresql+psycopg://rxnforge:rxnforge@localhost:5432/rxnforge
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

## Roadmap

- MVP: product fingerprint prediction from reactant graphs
- Next: reaction classification
- Next: graph-to-graph product generation
- Next: retrosynthesis prediction
- Next: attention/transformer GNN over atom-mapped reactions
- Next: large-scale training with on-disk graph datasets
- Next: experiment tracking with MLflow or Weights & Biases
