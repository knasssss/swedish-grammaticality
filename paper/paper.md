---
title: "Grading Swedish Grammaticality with a Fine-Tuned ModernBERT"
author: "Alexander Mannertorn"
date: "December 2026"
geometry: margin=2.3cm
fontsize: 11pt
---

| | |
|---|---|
| **Code** | github.com/Knasssss/swedish-grammaticality |
| **Model** | `Alexmannertorn/swedish-grammaticality-modernbert` |
| **Data** | `Alexmannertorn/swedish-grammaticality-data` |

## Approach

I fine-tuned **AI-Sweden-Models/ModernBERT-base** (149.6M parameters) end to end with a single-logit head, trained with binary cross-entropy against soft targets, so that sigmoid(logit) is the score. I chose a fine-tuned encoder over the alternatives for three reasons:

- **Compared with frozen embeddings (the starter baseline):** mean-pooled embeddings mostly encode topic and meaning, while a single wrong inflection barely moves them. Fine-tuning lets the model attend to the exact token that is wrong.
- **Compared with a decoder** (for example GPT-SW3 perplexity or prompting): an encoder sees the whole sentence in both directions in one forward pass. It is several times faster per sample, which matters because speed is part of the evaluation.
- **Base rather than large:** the base model has about 2.5× fewer parameters than ModernBERT-large, so it is faster and cheaper to run. Given the time limit, I spent effort on the training data rather than on model size.

At inference, `predict.py` sorts texts by length before batching so that each batch needs little padding, and it runs in fp16 on GPU.

## Data

The training set pairs correct texts with incorrect versions of the same texts, so the model learns the error itself rather than topic or style. It has three sources:

1. **DaLAJ-GED** (SuperLim 2.0; Volodina et al., 2023): sentences from Swedish L2 learner essays, each with one real error (lexical, morphological, syntactic, orthographic or punctuation), plus their corrected versions. The text was detokenized and deduplicated. The DaLAJ dev split is used for validation.
2. **Synthetic errors on Swedish Wikipedia:** 30,000 clean units of one to three sentences, filtered to remove bot-written stubs, lists and markup. Each unit is paired with a copy that has 1–6 errors inserted by `corrupt.py`. Its 14 rules target typical Swedish errors seen in the starter data:
   - grammatical gender and adjective agreement (*ett stor träd*)
   - definiteness (*den svenska sommar*)
   - verb forms and tense (*brukar springer*, *förra året reser vi*)
   - pronoun case and reflexive *sin* (*dem flesta*, *sålde deras hus*)
   - V2 word order (*förra året vi reste*) and *inte* placement
   - prepositions and split compounds (*sjuk sköterska*)
   - generic dropped or swapped words

   Wikipedia data is split into train and validation by article.
3. **The starter toy set** (478 examples), plus three extra corrupted copies of each good text.

The labels follow the toy data's graded scale: 0.95 for correct text, then 0.4, 0.2 and 0.1 for one, two and three errors, and 0.05 for four or more. This teaches the model that more errors should mean a lower score, which helps Spearman correlation and not only ROC-AUC. In total there are about 92,600 training rows and 8,100 validation rows (100,709 rows in all). Both splits are published on the Hub.

## Experiments

- **Error rules:** I developed them iteratively by applying each rule to the 239 good toy sentences and reading the output. Two early versions failed. The V2 rule also fired on prepositions and conjunctions that happen to end like verbs (*under*, *när*), producing word salad rather than a realistic error, so I restricted it to likely finite verbs. Random compound splitting produced unnatural splits (*uppsat serna*), so it now only splits at a linking *-s* (*arbets marknadens*). The rules have unit tests.
- **Training:** one epoch, AdamW at learning rate 5e-5 with 6% warmup and linear decay, batch size 32, max length 256, fp16 mixed precision and seed 0 throughout. It took 13.4 minutes on a T4 GPU.
- **Evaluation:** I used Spearman correlation with the graded score and ROC-AUC for good vs. poor. I measured these on the held-out validation set and on the starter's 120-example test set, which was never used for training, using the provided `evaluate.py`. The time measurement includes model loading.

## Results

| Model | Spearman | ROC-AUC | Samples/min | Hardware |
|---|---|---|---|---|
| Starter baseline (ModernBERT-large + SVR) | 0.528 | 0.783 | 714 | laptop CPU |
| **This model** | **0.791** | **0.939** | **880** | Colab T4 GPU |

On the validation set (DaLAJ dev + held-out Wikipedia), the model reaches Spearman 0.784 and ROC-AUC 0.932. Compared with the baseline, Spearman rises from 0.53 to 0.79 and ROC-AUC from 0.78 to 0.94. The 120 samples took 8.2 s in total, and most of that is fixed start-up cost (Python imports and model loading) rather than inference, so throughput will be considerably higher on a larger test set. The two numbers come from different hardware, so the speed comparison is only indicative.

## Limitations

- **Errors without a matching rule** are learned only from DaLAJ's limited set, so the model is weaker on them. Examples: noun plurals (*fem barner*), missing prepositions in fixed expressions (*ansöka studiemedel*) and tense sequence (*första gången hon har sett*).
- **Rule artefacts:** the rules work on surface patterns and sometimes produce a sentence that is still grammatical. Swapping *den/det* can give a valid but odd sentence, and swapping a preposition can give a different valid meaning. This adds label noise.
- **Unseen text types:** Wikipedia text is encyclopedic, so informal registers such as chat or lists, and very long texts beyond 256 tokens, which are truncated, are less well covered.
- **Punctuation and spelling:** DaLAJ also labels punctuation and spelling errors as incorrect, so a missing comma may be penalised about as much as a grammatical error.

**Next steps:** add more error rules (plural forms, fixed preposition phrases), use a Swedish morphological tagger to generate exact inflections, and try distilling the model into a smaller one for more speed.

## References

- Volodina, E., Mohammed, Y. A., Berdicevskis, A., Bouma, G. & Öhman, J. (2023). DaLAJ-GED – a dataset for Grammatical Error Detection tasks on Swedish. *NLP4CALL 2023*.
- Berdicevskis, A. et al. (2023). Superlim: A Swedish Language Understanding Evaluation Benchmark. *EMNLP 2023*.
- Warner, B. et al. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference. arXiv:2412.13663.
