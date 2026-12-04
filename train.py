"""Fine-tune a Swedish encoder to score grammatical correctness, and optionally publish it.

The model is the encoder plus one output logit. It is trained with binary cross-entropy
against soft targets (the graded scores from build_dataset.py), so sigmoid(logit) is a
score in [0, 1] that is lower for texts with more errors.

Usage:
    python build_dataset.py
    python train.py                          # saves the model to ./model
    python train.py --push                   # also uploads to <your-hf-user>/swedish-grammaticality-modernbert
"""

import argparse
import json
import math
import random
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from predict import MAX_LENGTH, score_texts

SEED = 0
BASE_MODEL = "AI-Sweden-Models/ModernBERT-base"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def evaluate(rows, tok, model, batch_size=128) -> dict:
    """Spearman against the graded score and ROC-AUC for good vs poor, as in evaluate.py."""
    model.eval()
    pred = score_texts([r["text"] for r in rows], tok, model, batch_size)
    model.train()
    return {"spearman": round(float(spearmanr([r["score"] for r in rows], pred).correlation), 4),
            "roc_auc": round(float(roc_auc_score([r["label"] == "good" for r in rows], pred)), 4)}


def print_worst(rows, tok, model, n=10):
    """Show the toy test examples the model misjudges most, for error analysis."""
    pred = score_texts([r["text"] for r in rows], tok, model)
    worst = sorted(zip(rows, pred), key=lambda x: -abs(x[0]["score"] - x[1]))[:n]
    print("\nLargest errors on the toy test set (true -> predicted):")
    for r, p in worst:
        print(f"  {r['score']:.2f} -> {p:.2f}  {r['text'][:150]}")


def toy_test_set():
    labels = {r["id"]: r for r in read_jsonl("data/test_labels.jsonl")}
    return [{**r, **labels[r["id"]]} for r in read_jsonl("data/test.jsonl")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--data", default="data/built", help="folder with train.jsonl and validation.jsonl")
    parser.add_argument("--output", default="model")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup", type=float, default=0.06, help="fraction of steps used for warmup")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--push", action="store_true", help="upload the model to the Hugging Face Hub")
    parser.add_argument("--hub-name", default="swedish-grammaticality-modernbert")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rows = read_jsonl(f"{args.data}/train.jsonl")
    val_rows = read_jsonl(f"{args.data}/validation.jsonl")
    test_rows = toy_test_set()  # the starter test set, never used for training
    print(f"{len(train_rows)} train, {len(val_rows)} validation, {len(test_rows)} toy test rows on {device}")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1).to(device)

    def collate(batch):
        enc = tok([r["text"] for r in batch], padding=True, truncation=True, max_length=MAX_LENGTH,
                  return_tensors="pt")
        enc["targets"] = torch.tensor([r["score"] for r in batch], dtype=torch.float32)
        return enc

    loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed))
    total_steps = math.ceil(len(loader) * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()
    step, start, running = 0, time.time(), 0.0
    while step < total_steps:
        for batch in loader:
            batch = batch.to(device)
            targets = batch.pop("targets")
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits.squeeze(-1)
            loss = loss_fn(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += loss.item()
            if step % 100 == 0:
                print(f"step {step}/{total_steps}  loss {running / 100:.4f}  {time.time() - start:.0f}s", flush=True)
                running = 0.0
            if step % args.eval_every == 0 or step == total_steps:
                print(f"  validation {evaluate(val_rows, tok, model)}  toy test {evaluate(test_rows, tok, model)}",
                      flush=True)
            if step == total_steps:
                break

    model.eval()
    results = {"validation": evaluate(val_rows, tok, model), "toy_test": evaluate(test_rows, tok, model),
               "train_minutes": round((time.time() - start) / 60, 1),
               "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
               "gpu": torch.cuda.get_device_name() if use_amp else "cpu"}
    print(json.dumps(results, indent=2))
    print_worst(test_rows, tok, model)
    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    json.dump({**results, **vars(args)}, open(f"{args.output}/training_results.json", "w"), indent=2)
    print(f"Saved model to {args.output}/")

    if args.push:
        from huggingface_hub import whoami
        repo_id = f"{whoami()['name']}/{args.hub_name}"
        model.push_to_hub(repo_id)
        tok.push_to_hub(repo_id)
        print(f"\nModel published: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
