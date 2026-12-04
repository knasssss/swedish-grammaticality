"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl

The model is a Swedish encoder fine-tuned with a single-logit head; the score is the
sigmoid of that logit. Texts are sorted by length before batching so that each batch
needs little padding, which is the main speed trick.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HUB_MODEL_ID = "Alexmannertorn/swedish-grammaticality-modernbert"
LOCAL_MODEL = Path(__file__).parent / "model"  # written by train.py; used if present
MAX_LENGTH = 256
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name_or_path: str):
    tok = AutoTokenizer.from_pretrained(name_or_path)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path, dtype=dtype)
    return tok, model.to(device).eval()


@torch.inference_mode()
def score_texts(texts: list[str], tok, model, batch_size: int = 64) -> list[float]:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LENGTH,
                  return_tensors="pt").to(device)
        probs = torch.sigmoid(model(**enc).logits.float().squeeze(-1)).tolist()
        for i, p in zip(idx, probs):
            scores[i] = p
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=str(LOCAL_MODEL) if LOCAL_MODEL.exists() else HUB_MODEL_ID,
                        help="Hugging Face model ID or local folder")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    tok, model = load_model(args.model)
    scores = score_texts([r["text"] for r in rows], tok, model, args.batch_size)
    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
