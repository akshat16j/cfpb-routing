# CFPB complaint routing

Routing US consumer-finance complaint narratives to one of 9 product categories.
The question is not "what is the best accuracy" but **what does each rung of the
model-complexity ladder actually buy**, measured on the same splits with the same
metrics, including the cost and latency each rung charges.

## Data

- Source: CFPB Consumer Complaint Database, complaints with a consumer narrative.
- Window: 2017-08-01 to 2023-07-31, deduplicated to **80,000** narratives, 9 product classes.
- Built by `sql/00_profile.sql` … `sql/09_split.sql` into `cfpb.duckdb`, table `model_split`.

The label distribution is severely imbalanced — credit reporting alone is 42,082 of
80,000 documents (52.6%):

| class | n |
|---|---|
| Credit reporting, credit repair services, or other personal consumer reports | 42,082 |
| Debt collection | 12,139 |
| Credit card or prepaid card | 7,531 |
| Checking or savings account | 5,534 |
| Mortgage | 5,370 |
| Money transfer, virtual currency, or money service | 2,417 |
| Vehicle loan or lease | 1,893 |
| Student loan | 1,792 |
| Payday loan, title loan, or personal loan | 1,242 |

**Accuracy is never reported as a headline here.** The majority class is 52.6% on the
random split and 64.3% on the temporal split, so accuracy alone flatters every model.
Macro-F1 is the headline metric throughout.

### Splits

Two schemes, both fixed in the database and never regenerated:

- `random_split` — stratified random 80/20.
- `temporal_split` — train 2017-08-01 → 2022-07-31 (54,705 docs), test 2022-08-01 → 2023-07-31 (25,295 docs).

The temporal split is the honest one: it is how the model would actually be deployed,
and it is where distribution drift shows up.

## Results

Full test sets, macro-F1 as headline. Arms 1 and 4 are directly comparable — same
splits, same test sets, same metric code.

### random_split (test n = 16,004)

| model | accuracy | macro-F1 | weighted-F1 | train s | ms / 1k docs |
|---|---|---|---|---|---|
| majority baseline | 0.526 | 0.077 | 0.363 | 0.0 | 0.0 |
| tfidf + logistic reg | **0.849** | **0.753** | **0.845** | 31.6 | 1.0 |
| tfidf + lightgbm | 0.846 | 0.742 | 0.843 | 109.4 | 23.9 |
| textcnn (scratch emb) | 0.830 | 0.733 | 0.829 | 856.5 | 482.2 |

### temporal_split (test n = 25,295)

| model | accuracy | macro-F1 | weighted-F1 | train s | ms / 1k docs |
|---|---|---|---|---|---|
| majority baseline | 0.643 | 0.087 | 0.503 | 0.0 | 0.0 |
| tfidf + logistic reg | **0.876** | **0.725** | **0.872** | 31.0 | 1.0 |
| tfidf + lightgbm | 0.871 | 0.721 | 0.868 | 104.4 | 24.2 |
| textcnn (scratch emb) | 0.863 | 0.712 | 0.860 | 662.4 | 484.6 |

**TF-IDF + logistic regression wins both splits.** Neither gradient boosting nor a
TextCNN over learned embeddings beats a linear model on bag-of-ngrams at n=80k, and
both cost far more to train and serve.

### Arm 3 — LLM (separate protocol, not directly comparable)

Arm 3 is scored on a **540-document class-balanced subsample** of the temporal test
set (60 per class), not the full 25,295-document test set. Its numbers must not be
read against the tables above.

| model | accuracy | macro-F1 | sec / 1k docs |
|---|---|---|---|
| tfidf + logreg (raw) | 0.678 | 0.680 | 0.2 |
| tfidf + logreg (prior-corrected) | 0.756 | 0.759 | 0.2 |
| llm zeroshot (gemini-3.1-flash-lite) | **0.902** | **0.902** | 67.6 |

The balanced eval set imposes a uniform prior on a model that learned a 47%-credit-reporting
training prior, which is why raw logreg scores *worse* here (0.680) than on the natural
temporal test set (0.725). Subtracting the log training prior — logit adjustment — recovers
it to 0.759. The LLM has no learned prior and needs no such correction. Both are reported.

Zero-shot LLM routing beats the corrected linear model by ~14 macro-F1 points, at roughly
**340,000× the inference latency** (67.6 s/1k vs 0.2 ms/1k) and a per-token API cost.

### Hybrid frontier

Routing only the least-confident documents to the LLM (`hybrid.py`, confidence from the
prior-corrected logreg posterior) buys most of the gain for a fraction of the cost:

| LLM share | macro-F1 | sec / 1k docs |
|---|---|---|
| 0% | 0.759 | 0.2 |
| 10% | 0.815 | 6.9 |
| **20%** | **0.850** | **13.7** |
| 50% | 0.889 | 33.9 |
| 100% | 0.902 | 67.6 |

Sending 20% of traffic to the LLM captures ~64% of the available gain at ~20% of the latency.

## Arm 4 — TextCNN, in detail

`textcnn.py`. Kim (2014): parallel Conv1d filters of width 3/4/5, 100 filters each, ReLU,
max-pool over time, concatenate, dropout 0.5, linear head. Embeddings (128-d) are learned
**from scratch** — no pretrained vectors — so the comparison isolates "does local word order
help" rather than "does external pretraining help". Tokenized with `transformers`
`bert-base-uncased`. Epochs are selected on a 10% validation set carved from train; each
test set is scored exactly once.

**It lost, as expected — but not uniformly.** On the two smallest classes the picture splits:

| class (temporal) | textcnn F1 | logreg F1 | delta |
|---|---|---|---|
| Payday loan, title loan, or personal loan (n=1,242) | 0.433 | 0.388 | **+0.045** |
| Student loan (n=1,792) | 0.766 | 0.741 | **+0.025** |
| Vehicle loan or lease (n=1,893) | 0.580 | 0.627 | −0.047 |

TextCNN **beats logreg on the hardest, smallest class on both splits** (payday loan:
+0.037 random, +0.045 temporal) while losing overall. It loses on vehicle loan on both.
So "the CNN holds up on the tail" is half true and should not be overclaimed: it helps
where the signal is diffuse phrasing, and hurts where the signal is a distinctive
vocabulary a linear model can key on directly.

Per-class logreg figures above were **recomputed** in `textcnn.py`. Note that
`results/arm1_per_class.txt` and `results/per_class_delta.csv` contain the **LightGBM**
report, not logreg — arm 1 writes `p_gbm` to those files.

## Limitations

- **34.0% of documents are truncated.** At `max_len=256`, a 2,000-row sample gives median
  177 tokens, p90 536, p99 1,350, max 4,978 — so about a third of narratives lose their
  tail before the CNN sees them. This is a real ceiling on arm 4, measured before training
  rather than rationalised after. At 512 tokens it would be 11.1% truncated, at 4× the
  convolution cost. TF-IDF has no such limit — it sees every token in the document, which
  is part of why it wins.
- **The random-split TextCNN is under-trained.** Validation macro-F1 was still rising at
  the final epoch (0.663 → 0.759, best = epoch 8 of 8), so its 0.733 is a lower bound, not
  a converged result. The temporal split did plateau (best = epoch 7, 0.735, with epoch 8
  at 0.733 — a plateau with noise, not a sharp overfitting decline). Hyperparameters were
  **not** re-tuned to close the gap; the first configuration run is the one reported.
- **Arm 3 uses a different, smaller, class-balanced evaluation set** (540 docs) than arms
  1 and 4 (full test sets). Its 0.902 is not interchangeable with the temporal-split table.
- Arm 3 covers zero-shot only on `gemini-3.1-flash-lite`; the few-shot and larger-model arms
  were blocked by a 20-requests/day free-tier quota.
- Deduplication and the 2017-08 boundary are inherited from the SQL build; complaints without
  a narrative are excluded entirely, which is a selection effect on who complains in writing.

## Reproducing

```bash
python arm1_tfidf.py     # baselines: majority, tfidf+logreg, tfidf+lightgbm
python textcnn.py        # arm 4: TextCNN, both splits (~25 min CPU)
python arm3_llm.py       # arm 3: LLM (needs GEMINI_API_KEY in .env)
python hybrid.py         # confidence-routed hybrid frontier
```

`common.py` holds the shared eval set, TF-IDF vectoriser, logreg model and training prior
used by arms 3 and the hybrid, so those scripts always score the same documents.

## Outputs

| file | contents |
|---|---|
| `results/arm1_results.csv` | arm 1 metrics, both splits |
| `results/arm1_per_class.txt` | arm 1 per-class report (**LightGBM**) |
| `results/arm4_textcnn.csv` | arm 4 metrics, both splits |
| `results/arm4_textcnn.json` | arm 4 full config, token stats, per-epoch val curve |
| `results/arm4_per_class.txt` | arm 4 per-class report + logreg delta, both splits |
| `results/arm3_results.csv` | arm 3 LLM vs logreg (balanced 540-doc subsample) |
| `results/hybrid_frontier.csv` | cost/quality frontier by LLM share |
