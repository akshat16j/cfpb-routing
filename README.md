# CFPB Complaint Routing — Classical vs LLM, and the Cost of the Gap

**Independent Project** · DuckDB · scikit-learn · LightGBM · PyTorch · Gemini API

Routing US consumer-finance complaints to the correct product category, benchmarked
across classical and LLM arms on the same held-out documents — with inference cost
and latency measured as first-class metrics.

Source: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
(17,004,291 complaints; 3.8M with published consumer narratives).

---

## Headline

The LLM wins on quality. It is not close, and it is not free.

| Arm | macro-F1 | s / 1k docs |
|---|---|---|
| Majority-class baseline | 0.087 | 0 |
| TF-IDF + logistic regression (raw) | 0.680 | 0.2 |
| TF-IDF + logistic regression (prior-corrected) | 0.759 | 0.2 |
| **Hybrid — least-confident 30% routed to LLM** | **0.871** | **20.4** |
| LLM zero-shot (`gemini-3.1-flash-lite`) | 0.902 | 67.6 |

*540 documents, 60 per class, sampled from the temporal test window (2022-08 → 2023-07).
LLM latency measured at free-tier rate limits with 60 complaints packed per request.*

**The deployment finding:** routing only the least-confident 30% of complaints to the LLM
recovers **79% of the quality gain at 30% of the inference cost**. The final quarter of
volume — going from 75% to 100% LLM coverage — buys **0.0055 macro-F1 for 16.8 additional
seconds per 1,000 documents**. Full-LLM routing is near-worthless at the margin.

### Full hybrid frontier

| LLM share of volume | macro-F1 | s / 1k docs |
|---|---|---|
| 0% | 0.759 | 0.2 |
| 5% | 0.791 | 3.6 |
| 10% | 0.815 | 6.9 |
| 20% | 0.850 | 13.7 |
| **30%** | **0.871** | **20.4** |
| 50% | 0.889 | 33.9 |
| 75% | 0.896 | 50.8 |
| 100% | 0.902 | 67.6 |

The curve is concave throughout, which is itself the calibration result: the classifier's
confidence scores carry real information about where it is wrong. A flat curve would have
meant they do not.

---

## A hypothesis that did not survive contact with the data

This project was designed expecting the opposite result — that a classical model would land
within a few macro-F1 points of the LLM at a fraction of the cost. It did not. Measured
fairly, the LLM leads by **14 points of macro-F1** and dominates on the small classes
(payday loan 0.875 vs 0.626; vehicle loan 0.949 vs 0.741).

That result is reported as found. The interesting question turned out not to be *which model
wins* but *what the 14 points cost* — which is what the hybrid frontier answers.

---

## Data preparation

### Locating a stable label taxonomy

The CFPB product taxonomy was revised twice inside the data. Ranking each label by its first
and last appearance surfaced three eras, and month-level inspection pinned both transitions:

- **April 2017** — old and new labels coexist (`Credit reporting` → `Credit reporting, credit
  repair services, or other personal consumer reports`; `Bank account or service` →
  `Checking or savings account`)
- **August 2023** — second transition (`Payday loan, title loan, or personal loan` →
  `…, or advance loan`)

The modelling window is **2017-08-01 → 2023-07-31**: strictly between both revisions, so the
label vocabulary is constant. This matters because the headline validation scheme is a
*temporal* holdout — a shifting label set across the split boundary would have confounded
distribution shift with a relabelling artifact.

A separate trap: `MIN`/`MAX` on label lifespan shows endpoints, not gaps. `Credit card` and
`Prepaid card` appear in both 2015 and 2026 but are absent from the entire window, having been
merged into `Credit card or prepaid card` throughout. They were removed from the label set
after returning zero rows.

**Window contents:** 1,286,144 narratives across 9 classes.

| Class | Share |
|---|---|
| Credit reporting, credit repair services, or other personal consumer reports | 59.76% |
| Debt collection | 13.39% |
| Credit card or prepaid card | 7.99% |
| Checking or savings account | 5.75% |
| Mortgage | 5.58% |
| Money transfer, virtual currency, or money service | 2.55% |
| Vehicle loan or lease | 1.93% |
| Student loan | 1.78% |
| Payday loan, title loan, or personal loan | 1.27% |

### Deduplication before splitting

**224,986 rows (17.5%) are exact duplicate narratives.** Credit-repair firms file templated
complaints in bulk, and because CFPB redacts names to `XXXX`, templates differing only by
name collapse to byte-identical text. The most frequent single narrative appears 2,150 times.

Deduplicating *before* splitting is mandatory: a duplicate spanning train and test turns
generalisation into memorisation. Deduplication also materially rebalanced the problem — the
majority class fell from 59.8% to 52.6%, because the bulk filings were overwhelmingly
credit-reporting complaints.

**Irreducible-error floor:** 865 narratives (18,532 rows, 1.44%) appear under more than one
product label. Identical text under conflicting labels cannot be separated by any model. These
were dropped and the figure reported rather than left as an unquantified error floor.

### Splits

80,000 documents sampled from the 1.06M deduplicated pool, with two split schemes computed
in SQL and materialised as columns, so the split is reproducible from the repository rather
than from a random seed:

- **Stratified random** — `NTILE(5)` partitioned by label, exactly 20% per class (63,996 / 16,004)
- **Temporal** — train 2017-08 → 2022-07, test 2022-08 → 2023-07 (54,705 / 25,295)

*(`train_test_split(..., stratify=y)` would produce an equivalent random split. SQL was used
because the temporal holdout has no scikit-learn equivalent, and doing both the same way keeps
them comparable.)*

---

## Distribution shift, measured before modelling

Class shares moved substantially across the temporal boundary:

| Class | Train | Test | Shift |
|---|---|---|---|
| Credit reporting | 47.20% | 64.29% | **+17.09 pp** |
| Debt collection | 17.86% | 9.37% | −8.48 pp |
| Mortgage | 7.98% | 3.97% | −4.01 pp |
| Credit card or prepaid card | 10.24% | 7.62% | −2.63 pp |
| Student loan | 2.69% | 1.28% | −1.41 pp |
| Checking or savings account | 6.55% | 7.72% | +1.17 pp |

Recording this *before* fitting anything produced a testable prediction: a model trained on
the old prior would show **rising accuracy and falling macro-F1** on the temporal split, since
accuracy is buoyed by the growing majority class while macro-F1 weights all nine classes
equally.

---

## Arm 1 — TF-IDF classical models

| Split | Model | Accuracy | macro-F1 | Train (s) | ms / 1k docs |
|---|---|---|---|---|---|
| Random | Majority baseline | 0.526 | 0.077 | 0 | 0 |
| Random | TF-IDF + logistic regression | 0.849 | 0.753 | 32 | 1.0 |
| Random | TF-IDF + LightGBM | 0.846 | 0.742 | 109 | 23.9 |
| Temporal | Majority baseline | 0.643 | 0.087 | 0 | 0 |
| Temporal | TF-IDF + logistic regression | 0.876 | **0.725** | 31 | 1.0 |
| Temporal | TF-IDF + LightGBM | 0.871 | 0.721 | 104 | 24.2 |

The vectoriser is fitted on training data only and applied to test — fitting on the full corpus
would leak test vocabulary and IDF weights into the features. The majority baseline uses the
*training* majority class, since the test distribution is unknown at deployment time.

**Prediction confirmed.** Random → temporal: accuracy **rises** 0.849 → 0.876 while macro-F1
**falls** 0.753 → 0.725. Same model, same features, opposite verdicts. A classifier that is
52.6% accurate scores 0.077 macro-F1 — this is why accuracy is not reported as a headline
metric on imbalanced data.

**Second finding, unplanned: LightGBM loses to logistic regression** on both splits, at 3.4×
the training time and **24× the inference latency**. Gradient boosting is structurally poor on
10,000 sparse text features — tree split-finding wastes nearly all its work on columns that are
zero for most documents, while a linear model operates natively in that space. Logistic
regression became the champion classical arm; the LightGBM row is retained rather than deleted.

### Where the degradation lives

| Class | Random F1 | Temporal F1 | Δ |
|---|---|---|---|
| Money transfer, virtual currency, or money service | 0.727 | 0.652 | **−0.075** |
| Debt collection | 0.764 | 0.714 | −0.050 |
| Payday loan, title loan, or personal loan | 0.427 | 0.385 | −0.042 |
| Credit card or prepaid card | 0.770 | 0.745 | −0.025 |
| Vehicle loan or lease | 0.623 | 0.608 | −0.016 |
| Mortgage | 0.889 | 0.879 | −0.009 |
| Student loan | 0.782 | 0.774 | −0.008 |
| Checking or savings account | 0.783 | 0.790 | +0.007 |
| Credit reporting | 0.913 | 0.942 | +0.029 |

Low absolute F1 and degradation under shift are different phenomena. Payday loan and vehicle
loan score poorly on *both* splits — a small-class problem, not a shift problem. The classes
that actually degrade are money transfer and debt collection, and they degrade for **different
reasons**:

**Debt collection — prior shift.** Its share fell 8.48 pp, the largest drop in the data. The
model over-predicts the class relative to its new frequency, so precision (0.698) falls below
recall (0.730). The mix changed; the language did not.

**Money transfer — concept shift.** Its prior barely moved (−0.86 pp), yet it degraded most.
Prior shift cannot explain it. Term-frequency comparison between the two periods shows
**vocabulary substitution**: crypto-era terms collapse (`coinbase` 0.038 → 0.007;
`kraken`, `litecoin`, `ltc`, `mtcn` → 0.000) while P2P payment terms rise (`zelle` +0.011,
`venmo` +0.010, `wise` +0.007). `scam` and `fraudulent` both rise. The complaints are not just
about different platforms — they describe a different kind of problem. The model had learned
crypto-exchange vocabulary as a money-transfer signal, and that signal disappeared.

*Methodological note: the first drift metric was a frequency ratio, which is unstable when the
denominator approaches zero and surfaced smoothing artifacts rather than signal. It was replaced
with absolute frequency difference among terms present in both periods, plus a separate list of
terms that vanish entirely. Both metrics are retained in `results/drift_terms_money_transfer.csv`.*

---

## Arm 3 — LLM zero-shot

`gemini-3.1-flash-lite`, temperature 0, extended thinking disabled, structured JSON output,
model version pinned rather than aliased so the evaluation reproduces.

Evaluated on 540 documents, 60 per class, drawn from the temporal test window. Class-balanced
rather than proportional, so the comparison is meaningful on exactly the classes where the
classical model is weakest.

**Prior correction.** A class-balanced evaluation set imposes an artificial prior shift on a
classifier that has learned the training prior — visible as credit-reporting precision 0.407
against recall 0.983. Logit adjustment (subtracting the log training prior) moves logistic
regression from **0.680 → 0.759** macro-F1. The LLM has no learned prior and needs no
correction. Both figures are reported; the corrected one is the fair comparison.

| Class | logreg (corrected) F1 | LLM F1 |
|---|---|---|
| Mortgage | 0.903 | 0.984 |
| Student loan | 0.879 | 0.975 |
| Credit reporting | 0.766 | 0.848 |
| Credit card or prepaid card | 0.752 | 0.909 |
| Vehicle loan or lease | 0.741 | 0.949 |
| Money transfer | 0.733 | 0.862 |
| Checking or savings account | 0.729 | 0.898 |
| Debt collection | 0.702 | 0.817 |
| Payday loan | 0.626 | 0.875 |

**Cost:** 88,090 input and 12,089 output tokens for 540 documents — roughly 163 in / 22 out per
complaint. Latency 67.6 s per 1,000 documents against 0.2 s for logistic regression: **338×**.

**Robustness:** 540 of 540 documents classified, **zero invalid responses**, with 60 complaints
packed into a single request. Invalid rate is tracked as a first-class metric — an LLM that
returns a label outside the taxonomy has failed, and classical models cannot fail that way.

---

## Arm 4 — TextCNN

Kim (2014) over embeddings learned **from scratch**: parallel Conv1d filters of width 3/4/5,
100 filters each, ReLU, max-pool over time, dropout 0.5, linear head. `bert-base-uncased`
tokenizer, no pretrained vectors — so the comparison isolates *does local word order help*
rather than *does external pretraining help*. Scored on the full test sets, same metric code
as arm 1, so these rows are directly comparable to the arm 1 table above.

| Split | Model | Accuracy | macro-F1 | Train (s) | ms / 1k docs |
|---|---|---|---|---|---|
| Random | TF-IDF + logistic regression | 0.849 | **0.753** | 32 | 1.0 |
| Random | TextCNN (scratch emb) | 0.830 | 0.733 | 1,542 | 560 |
| Temporal | TF-IDF + logistic regression | 0.876 | **0.725** | 31 | 1.0 |
| Temporal | TextCNN (scratch emb) | 0.865 | 0.714 | 1,093 | 601 |

**It loses on both splits** — by 1.9 macro-F1 points on random and 1.1 on temporal — at ~35×
the training time and **~600× the inference latency**. Third arm, same verdict as LightGBM:
nothing beats a linear model on TF-IDF n-grams at n=80k.

**Epoch selection.** Validation is carved from train (10%, stratified); the test set is scored
exactly once. Training runs to convergence with early stopping on validation macro-F1
(patience 5, min_delta 5e-4, cap 40) rather than to a fixed budget, so the epoch count is not
a hyperparameter I chose after seeing results.

**It overfits, and "it just needed more training" is ruled out by measurement.** Random split
peaks at epoch 8 of 13 (val 0.759 → 0.729); temporal peaks at epoch 6 of 11 (0.738 → 0.718).
In both cases validation macro-F1 turns over while training loss keeps falling (0.88 → 0.24
and 0.97 → 0.30) — the textbook signature. An earlier fixed 8-epoch budget stopped random_split
*exactly* on its peak by coincidence, which made the model look like it had headroom left. It
does not.

**Truncation, measured before training rather than rationalised after.** At `max_len=256`, a
2,000-row sample gives median 177 tokens, p90 536, p99 1,350, max 4,978 — **34.0% of documents
are truncated**. TF-IDF reads every token of every document; the CNN reads the first 256 of a
third of them. At 512 tokens truncation would fall to 11.1%, at ~4× the convolution cost. This
is the one measured deficiency that could still be an artifact of configuration rather than
architecture.

**No reliable small-class advantage.** An earlier fixed-budget run appeared to show TextCNN
beating logistic regression on the smallest class on both splits. That did not survive training
to convergence — the per-class deltas flip sign between splits:

| Class | Random Δ vs logreg | Temporal Δ vs logreg |
|---|---|---|
| Payday loan, title loan, or personal loan | **+0.037** | −0.007 |
| Student loan | −0.040 | **+0.043** |
| Vehicle loan or lease | −0.028 | −0.006 |

With 249–529 test documents per tail class, swings of ±0.04 are not distinguishable from noise.
The durable statement is the negative one: TextCNN does not beat logistic regression on any
class consistently across both splits.

*Note: `results/arm1_per_class.txt` and `results/per_class_delta.csv` hold the **LightGBM**
report, not logistic regression — arm 1 writes `p_gbm` to those files. The logreg per-class
figures above are recomputed in `textcnn.py`.*

*Reproducibility fix found here: weight init and dropout draw from the global torch RNG, so
with both splits training in one process the second split's result depended on how many epochs
the first had run. `torch.manual_seed` is now called per split; random_split scores an identical
0.7333 across all runs.*

---

## Limitations

- **Batch confound.** The free-tier API is request-limited (20/day), not token-limited, so
  throughput came from packing ~60 complaints per request. Neighbour influence within a batch
  could not be ruled out at this quota. With a paid key the correct test is single-document
  requests, measuring the gap.
- **Evaluation size.** 60 documents per class gives roughly ±12 pp on per-class estimates at
  95% confidence. Class-level conclusions are directional.
- **Balanced evaluation set.** The hybrid frontier is measured on a class-balanced set. Under
  the natural 64%-credit-reporting test distribution the classical model fares relatively
  better and the optimal LLM share would differ.
- **Selection effect.** Only complaints where the consumer opted in to publication have
  narratives — about 22% of all complaints. Results apply to that subpopulation.
- **Single LLM arm.** A second model was planned for a two-point cost/quality frontier but was
  blocked by the daily request cap.
- **TextCNN truncation.** 34.0% of narratives exceed the 256-token window, so arm 4 sees a
  third of documents only in part. The comparison against TF-IDF, which reads every token, is
  therefore not fully like-for-like on long complaints.
- **Tail-class estimates in arm 4 are noisy.** The three smallest classes have 249–529 test
  documents, and their per-class deltas against logistic regression flip sign between the two
  splits. No small-class conclusion is drawn from them.

## Not attempted

Calibration curves and Brier scores; an explicit misroute/escalation cost matrix; few-shot
prompting; embedding-based features; SHAP interpretability; FastAPI/Docker packaging. The
hybrid frontier supplies the routing-threshold argument these were intended to support; the
remainder were cut for time and are listed here rather than omitted silently.

**Pretrained embeddings** are deliberately excluded rather than merely untried: they would
confound *does local word order help* with *does external pretraining help*, which is the
question arm 4 exists to isolate. A BERT fine-tune would likely beat logistic regression here;
it would also answer a different question.

---

## Run it

```bash
pip install -r requirements.txt
# download complaints.csv.zip from the CFPB link above into data/raw/

python q.py sql/01_load.sql            # load 17M rows, capture rejects
python q.py sql/02_label_lifespan.sql  # locate taxonomy eras
python q.py sql/03_junk_check.sql
python q.py sql/04_boundary_2017.sql   # pin transition months
python q.py sql/05_boundary_2023.sql
python q.py sql/06_model_base.sql      # stable window, 9 classes
python q.py sql/07_dupe_check.sql
python q.py sql/08_ambiguity.sql       # irreducible error floor
python q.py sql/09_split.sql           # dedup, sample, both splits
python q.py sql/10_prior_shift.sql

python arm1_tfidf.py                   # baseline, logreg, LightGBM × 2 splits
python drift_diagnostic.py             # term-level shift decomposition
python arm3_llm.py                     # LLM arm (needs GEMINI_API_KEY in .env)
python textcnn.py                      # TextCNN arm, both splits to convergence (~45 min CPU)
python hybrid.py                       # confidence-routing frontier
```

`data/raw/` and the DuckDB file are gitignored; everything in `results/` is committed, so every
number above is reproducible from this repository.
