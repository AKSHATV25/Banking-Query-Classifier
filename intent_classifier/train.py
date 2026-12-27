"""Fine-tune DistilBERT with a plain PyTorch loop: python -m intent_classifier.train"""

import argparse
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .config import MAX_LENGTH, MODEL_DIR, REPORTS_DIR, SEED, TARGET_ACCEPTED_ACCURACY
from .data import load_splits
from .metrics import choose_threshold, classification_scores

BASE_MODEL = "distilbert/distilbert-base-uncased"
BASE_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def make_loader(frame, tokenizer, batch_size: int, shuffle: bool) -> DataLoader:
    def collate(rows):
        texts, labels = zip(*rows)
        # Padding per batch rather than to MAX_LENGTH: most queries are short.
        batch = tokenizer(
            list(texts), padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        )
        batch["labels"] = torch.tensor(labels)
        return batch

    rows = list(zip(frame["text"], frame["label"]))
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def optimizer_groups(model, weight_decay: float) -> list[dict]:
    """Weight decay applies to weight matrices, not to biases or LayerNorm."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@torch.inference_mode()
def predict_probs(model, loader, device) -> np.ndarray:
    model.eval()
    chunks = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        chunks.append(model(**batch).logits.float().softmax(-1).cpu())
    return torch.cat(chunks).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    train, val, _, labels = load_splits()
    print(f"Training on {device}: {len(train)} train, {len(val)} validation queries", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
        dtype=torch.float32,
        use_kernels=False,  # do not download compiled kernels from the Hub
    ).to(device)

    train_loader = make_loader(train, tokenizer, args.batch_size, shuffle=True)
    val_loader = make_loader(val, tokenizer, 128, shuffle=False)
    optimizer = torch.optim.AdamW(optimizer_groups(model, args.weight_decay), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history, best_f1 = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running_loss = time.perf_counter(), 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # A lower scale means fp16 overflowed and the optimizer step was skipped.
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            running_loss += loss.item()

        probs = predict_probs(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / len(train_loader),
            **{f"val_{k}": v for k, v in classification_scores(val["label"], probs.argmax(1)).items()},
            "seconds": round(time.perf_counter() - start, 1),
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        if row["val_macro_f1"] > best_f1:
            best_f1 = row["val_macro_f1"]
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            threshold = choose_threshold(val["label"], probs, TARGET_ACCEPTED_ACCURACY)
            (MODEL_DIR / "inference_config.json").write_text(
                json.dumps({"review_threshold": threshold, "max_length": MAX_LENGTH}, indent=2)
            )

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "training_history.json").write_text(
        json.dumps({"args": vars(args), "device": str(device), "history": history}, indent=2)
    )
    print(f"Best validation macro F1 {best_f1:.4f}; saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
