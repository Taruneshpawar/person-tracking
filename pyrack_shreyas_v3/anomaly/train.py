from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import PoseSequenceDataset, read_csv_rows
from .model import STGNFAnomalyModel
from .skeleton import adjacency_tensor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def assert_video_split_integrity(split_manifest_path: Path) -> None:
    rows = read_csv_rows(split_manifest_path)
    seen: dict[str, str] = {}
    for row in rows:
        source = row["source_video"]
        split = row["split"]
        if source in seen and seen[source] != split:
            raise RuntimeError(f"Source-video leakage detected for {source}: {seen[source]} and {split}")
        seen[source] = split


def mean_epoch_loss(model: STGNFAnomalyModel, loader: DataLoader, optimizer: torch.optim.Optimizer | None, device: torch.device) -> float:
    total = 0.0
    count = 0
    training = optimizer is not None
    model.train(training)
    for batch, _ in loader:
        batch = batch.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        scores = model(batch)
        loss = scores.mean()
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        total += float(loss.detach().cpu()) * len(batch)
        count += len(batch)
    return total / max(count, 1)


@torch.no_grad()
def collect_scores(model: STGNFAnomalyModel, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    scores = []
    for batch, _ in loader:
        batch = batch.to(device, non_blocking=True)
        scores.append(model.anomaly_score(batch).detach().cpu().numpy())
    return np.concatenate(scores) if scores else np.empty((0,), dtype=np.float32)


def write_history(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_nll", "val_normal_nll"])
        writer.writeheader()
        writer.writerows(rows)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train compact STG-NF-style pose anomaly model on normal sequences only.")
    parser.add_argument("--poc-dir", default="data/pose_sequences_poc")
    parser.add_argument("--checkpoint-dir", default="checkpoints/pose_anomaly")
    parser.add_argument("--outputs-dir", default="outputs/pose_anomaly")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--flow-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    poc_dir = Path(args.poc_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    outputs_dir = Path(args.outputs_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    sequences_path = poc_dir / "sequences_normalized.npy"
    metadata_path = poc_dir / "metadata.csv"
    split_manifest_path = poc_dir / "split_manifest.csv"
    assert_video_split_integrity(split_manifest_path)

    train_ds = PoseSequenceDataset(sequences_path, metadata_path, split_manifest_path, {"train"})
    val_ds = PoseSequenceDataset(sequences_path, metadata_path, split_manifest_path, {"val"})
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Need non-empty train/val splits, got train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    adjacency = adjacency_tensor(device)
    model = STGNFAnomalyModel(adjacency, embedding_dim=args.embedding_dim, flow_layers=args.flow_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict] = []
    checkpoint_path = checkpoint_dir / "best_model.pth"

    for epoch in range(1, args.epochs + 1):
        train_loss = mean_epoch_loss(model, train_loader, optimizer, device)
        with torch.no_grad():
            val_loss = mean_epoch_loss(model, val_loader, None, device)
        history.append({"epoch": epoch, "train_nll": train_loss, "val_normal_nll": val_loss})
        print(f"epoch={epoch:03d} train_nll={train_loss:.4f} val_normal_nll={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "embedding_dim": args.embedding_dim,
                    "flow_layers": args.flow_layers,
                    "seed": args.seed,
                    "architecture": "3 ST-GCN blocks (3->32->64->128), global pooling, 64-d embedding, 4-layer RealNVP flow",
                    "trainable_parameters": count_parameters(model),
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    write_history(outputs_dir / "training_history.csv", history)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    val_scores = collect_scores(model, val_loader, device)
    threshold = float(np.percentile(val_scores, 95)) if len(val_scores) else float("inf")

    threshold_payload = {
        "threshold": threshold,
        "method": "95th percentile of NORMAL validation anomaly scores",
        "val_score_count": int(len(val_scores)),
        "val_score_mean": float(np.mean(val_scores)) if len(val_scores) else None,
        "val_score_median": float(np.median(val_scores)) if len(val_scores) else None,
        "best_epoch": best_epoch,
        "best_val_normal_nll": best_val,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "train_sequences": len(train_ds),
        "val_sequences": len(val_ds),
        "batch_size": args.batch_size,
        "epochs_trained": history[-1]["epoch"] if history else 0,
        "trainable_parameters": checkpoint["trainable_parameters"],
    }
    (checkpoint_dir / "threshold.json").write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    print(json.dumps({
        "checkpoint": str(checkpoint_path),
        "threshold": str(checkpoint_dir / "threshold.json"),
        "training_history": str(outputs_dir / "training_history.csv"),
        **threshold_payload,
    }, indent=2))


if __name__ == "__main__":
    main()

