# Swedish grammaticality scoring

A model that reads Swedish text and returns a score from 0 to 1, lower when the text has grammatical errors.

- **Model:** [`Alexmannertorn/swedish-grammaticality-modernbert`](https://huggingface.co/Alexmannertorn/swedish-grammaticality-modernbert): [AI-Sweden-Models/ModernBERT-base](https://huggingface.co/AI-Sweden-Models/ModernBERT-base) (149.6M parameters) fine-tuned with a single-logit head.
- **Data:** [`Alexmannertorn/swedish-grammaticality-data`](https://huggingface.co/datasets/Alexmannertorn/swedish-grammaticality-data): real learner errors from DaLAJ-GED plus Swedish Wikipedia sentences with rule-based errors.
- **Paper:** [`paper/paper.pdf`](paper/paper.pdf)

## Usage

```bash
pip install -r requirements.txt
python predict.py --input data/test.jsonl --output scores.jsonl   # downloads the model from the Hub
python evaluate.py                                                # Spearman, ROC-AUC and speed on the starter test set
```

## How it works

1. `build_dataset.py` collects correct texts and incorrect versions of the same texts:
   - **DaLAJ-GED** (SuperLim 2.0): sentences from Swedish learner essays with one real error each, plus their corrections.
   - **Swedish Wikipedia:** 30,000 clean units of one to three sentences. Each is paired with a copy that has one to six errors added by `corrupt.py`.
   - **The starter toy set** (`data/train.jsonl`), plus extra corrupted copies of its good texts.

   Targets follow the toy data: 0.95 for correct text, 0.4 with one error, 0.2 with two, 0.1 with three and 0.05 for more.
2. `corrupt.py` inserts typical Swedish errors with transparent rules: en/ett gender, adjective agreement, definiteness, verb forms, tense, pronoun case, reflexive *sin*, V2 word order, *inte* placement, prepositions, split compounds, dropped words and swapped words.
3. `train.py` fine-tunes the encoder for one epoch with binary cross-entropy against those soft targets, so `sigmoid(logit)` is the score.
4. `predict.py` sorts texts by length before batching, which cuts padding, and runs in fp16 on GPU.

## Reproduce from scratch

Every random step is seeded (`SEED = 0`), dependency versions are pinned in `requirements.txt` and the DaLAJ download is pinned to a fixed Hub revision.

```bash
pip install -r requirements.txt
python build_dataset.py            # add --push to publish the dataset to your Hub account
python train.py                    # about 10 minutes on a T4 GPU; add --push to publish the model
python evaluate.py                 # uses ./model if it exists, otherwise the Hub model
pytest tests                       # unit tests for the error rules
```

To train without a local GPU, open [`colab.ipynb`](colab.ipynb) in Google Colab, pick a T4 GPU and choose **Run all**.

## Results

On the 120-example starter test set (`data/test.jsonl`), which was never used for training:

| Model | Spearman | ROC-AUC | Samples/min | Hardware |
|---|---|---|---|---|
| Starter baseline (ModernBERT-large embeddings + SVR) | 0.528 | 0.783 | 714 | laptop CPU |
| This model (ModernBERT-base, fine-tuned) | **0.791** | **0.939** | 880 | Colab T4 GPU |

On the validation set (DaLAJ-GED dev + held-out Wikipedia, 8.1k rows), Spearman is 0.784 and ROC-AUC 0.932. Training took 13.4 minutes on a T4. Most of the 8.2 s test run is model loading, so throughput grows on larger inputs.

## Files

| File | Purpose |
|---|---|
| `corrupt.py` | Rule-based Swedish error generator |
| `build_dataset.py` | Builds and publishes the training data |
| `train.py` | Fine-tunes and publishes the model |
| `predict.py` | Required submission interface |
| `evaluate.py` | Evaluation script from the starter code |
| `colab.ipynb` | One-click training on Colab |
| `data/` | Starter toy data (train, test and test labels) |

## Licences

DaLAJ-GED is CC BY 4.0 (Volodina et al., 2023). Swedish Wikipedia text is CC BY-SA 4.0.
