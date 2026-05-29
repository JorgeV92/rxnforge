"""Typer CLI for the reaction GNN project."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(help="USPTO reaction graph neural network utilities.")


@app.command("download")
def download(
    limit: int | None = typer.Option(None, help="Optional per-split row limit."),
    output_dir: Path = typer.Option(Path("data/raw"), help="Output directory for raw splits."),
) -> None:
    """Download USPTO splits through PyTDC."""
    from reaction_gnn.data.download_uspto import download_uspto

    written = download_uspto(output_dir=output_dir, limit=limit)
    for split_name, path in written.items():
        typer.echo(f"wrote {split_name}: {path}")


@app.command("build-graphs")
def build_graphs(
    split: str = typer.Option("all", help="Split to build: train, valid, test, or all."),
    root: Path = typer.Option(Path("data"), help="Data root containing raw/ and pyg/."),
    limit: int | None = typer.Option(None, help="Optional row limit."),
    fingerprint_size: int = typer.Option(2048, help="Morgan fingerprint bit size."),
    fingerprint_radius: int = typer.Option(2, help="Morgan fingerprint radius."),
) -> None:
    """Build PyG graph datasets from raw split CSV files."""
    from reaction_gnn.data.dataset import ReactionGraphDataset

    splits = ("train", "valid", "test") if split == "all" else (split,)
    for split_name in splits:
        dataset = ReactionGraphDataset(
            root=root,
            split=split_name,
            limit=limit,
            fingerprint_size=fingerprint_size,
            fingerprint_radius=fingerprint_radius,
        )
        typer.echo(f"built {split_name}: {len(dataset)} graphs")


@app.command("train")
def train(
    config: Path = typer.Option(Path("configs/baseline.yaml"), help="Training config path."),
    batch_size: int | None = typer.Option(None),
    epochs: int | None = typer.Option(None),
    learning_rate: float | None = typer.Option(None),
    hidden_dim: int | None = typer.Option(None),
    model_type: str | None = typer.Option(None, help="gcn, gin, or gat"),
    device: str | None = typer.Option(None, help="auto, cpu, cuda, or mps"),
) -> None:
    """Train a baseline reaction GNN."""
    from reaction_gnn.training.train import train_from_config

    checkpoint = train_from_config(
        config_path=config,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        hidden_dim=hidden_dim,
        model_type=model_type,
        device=device,
    )
    typer.echo(f"best checkpoint: {checkpoint}")


@app.command("evaluate")
def evaluate(
    checkpoint: Path = typer.Option(..., help="Checkpoint path, for example checkpoints/best.pt."),
    split: str = typer.Option("test", help="Split to evaluate."),
    batch_size: int | None = typer.Option(None),
    limit: int | None = typer.Option(None),
    device: str = typer.Option("auto", help="auto, cpu, cuda, or mps"),
) -> None:
    """Evaluate a trained checkpoint."""
    from reaction_gnn.training.evaluate import evaluate_checkpoint

    metrics = evaluate_checkpoint(
        checkpoint_path=checkpoint,
        split=split,
        batch_size=batch_size,
        limit=limit,
        device=device,
    )
    for key, value in metrics.items():
        typer.echo(f"{key}: {value:.4f}")


@app.command("load-db")
def load_db(
    split: str = typer.Option("train", help="Raw split to load into Postgres."),
    limit: int | None = typer.Option(None, help="Optional row limit."),
    raw_dir: Path = typer.Option(Path("data/raw"), help="Raw split directory."),
    database_url: str | None = typer.Option(None, help="Override DATABASE_URL."),
) -> None:
    """Load downloaded USPTO split metadata into PostgreSQL."""
    from reaction_gnn.db.load_to_postgres import load_split_to_postgres

    inserted = load_split_to_postgres(
        split=split,
        raw_dir=raw_dir,
        limit=limit,
        database_url=database_url,
    )
    typer.echo(f"loaded {inserted} reactions")


if __name__ == "__main__":
    app()
