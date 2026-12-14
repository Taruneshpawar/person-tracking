"""Fine-tune VideoMAE on MNNIT normal-vs-shoplifting clips.

Use a CUDA cloud GPU. This program refuses CPU training unless explicitly
overridden because a VideoMAE base model is impractical on this laptop's
current CPU-only PyTorch installation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from videomae.mnnit_dataset import ID_TO_LABEL, MNNITFrameDataset, make_collate_fn


def metrics(logits: list[torch.Tensor], labels: list[torch.Tensor]) -> dict[str, float]:
    prediction = torch.cat(logits).argmax(dim=1)
    truth = torch.cat(labels)
    tp = int(((prediction == 1) & (truth == 1)).sum())
    fp = int(((prediction == 1) & (truth == 0)).sum())
    fn = int(((prediction == 0) & (truth == 1)).sum())
    accuracy = float((prediction == truth).float().mean())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "true_positive": tp, "false_positive": fp, "false_negative": fn}


def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    logits, labels = [], []
    with torch.inference_mode():
        for batch in loader:
            labels.append(batch.pop("labels"))
            batch = {key: value.to(device) for key, value in batch.items()}
            logits.append(model(**batch).logits.cpu())
    return metrics(logits, labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="MCG-NJU/videomae-base")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--allow-cpu-training", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch cannot see an NVIDIA GPU.")
    if device_name == "cpu" and not args.allow_cpu_training:
        raise RuntimeError("Refusing impractically slow CPU VideoMAE training. Use a cloud CUDA GPU.")
    device = torch.device(device_name)

    from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification
    id2label = dict(ID_TO_LABEL)
    label2id = {name: index for index, name in id2label.items()}
    processor = VideoMAEImageProcessor.from_pretrained(args.model)
    model = VideoMAEForVideoClassification.from_pretrained(
        args.model, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
    ).to(device)
    collate = make_collate_fn(processor)
    train = DataLoader(MNNITFrameDataset(args.data_root, "train"), batch_size=args.batch_size,
                       shuffle=True, num_workers=args.num_workers, collate_fn=collate)
    val = DataLoader(MNNITFrameDataset(args.data_root, "val"), batch_size=args.batch_size,
                     shuffle=False, num_workers=args.num_workers, collate_fn=collate)
    test = DataLoader(MNNITFrameDataset(args.data_root, "test"), batch_size=args.batch_size,
                      shuffle=False, num_workers=args.num_workers, collate_fn=collate)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train:
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch, labels=labels).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()))
        validation = evaluate(model, val, device)
        report = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": validation}
        history.append(report)
        print(json.dumps(report))
        if validation["f1"] > best_f1:
            best_f1 = validation["f1"]
            model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)
    best_model = VideoMAEForVideoClassification.from_pretrained(output_dir).to(device)
    report = {"model": args.model, "dataset": str(Path(args.data_root).resolve()), "device": device_name,
              "best_validation_f1": best_f1, "history": history, "test": evaluate(best_model, test, device)}
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("final_test=" + json.dumps(report["test"]))
    print(f"saved_model={output_dir.resolve()}")


if __name__ == "__main__":
    main()

