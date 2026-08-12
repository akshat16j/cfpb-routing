"""Arm 4: TextCNN (Kim 2014) over learned-from-scratch embeddings.

Joins the arm-1 benchmark as a fourth model. Same splits, same metric columns,
same protocol. Epochs are selected on a validation set carved from TRAIN; the
test set is scored exactly once per split.
"""
import json, random, time
import duckdb, numpy as np, pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer

CFG = dict(
    tokenizer="bert-base-uncased",
    max_len=256,
    emb_dim=128,
    filter_widths=[3, 4, 5],
    n_filters=100,
    dropout=0.5,
    lr=1e-3,
    batch_size=64,
    max_epochs=40,
    patience=5,
    min_delta=5e-4,
    val_frac=0.10,
    seed=42,
    pretrained_embeddings=False,
    epoch_selection="val macro-F1, validation carved from train",
    stopping="early stopping on val macro-F1 (patience 5, min_delta 5e-4); "
             "replaced a fixed 8-epoch budget which, on random_split, happened "
             "to stop exactly on the validation peak",
)

SEED = CFG["seed"]
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)

con = duckdb.connect("cfpb.duckdb", read_only=True)
df = con.sql("SELECT * FROM model_split").df()
le = LabelEncoder().fit(df.label)
CLASSES = list(le.classes_)

tok = AutoTokenizer.from_pretrained(CFG["tokenizer"])

# ---------- token length distribution (measured before training, not guessed) ----------
sample = df.narrative.sample(2000, random_state=SEED).tolist()
raw_lens = np.array([len(tok.encode(t, add_special_tokens=True, truncation=False))
                     for t in sample])
TOKEN_STATS = dict(
    sample_n=len(raw_lens),
    median=int(np.percentile(raw_lens, 50)),
    p90=int(np.percentile(raw_lens, 90)),
    p99=int(np.percentile(raw_lens, 99)),
    mean=round(float(raw_lens.mean()), 1),
    max=int(raw_lens.max()),
    max_len=CFG["max_len"],
    truncated_share=round(float((raw_lens > CFG["max_len"]).mean()), 4),
)
print("===== token length (2,000-row sample, bert-base-uncased) =====")
print(f"median {TOKEN_STATS['median']}  p90 {TOKEN_STATS['p90']}  p99 {TOKEN_STATS['p99']}  "
      f"mean {TOKEN_STATS['mean']}  max {TOKEN_STATS['max']}")
print(f"max_len={CFG['max_len']} -> {TOKEN_STATS['truncated_share']*100:.1f}% of documents truncated")
for L in [128, 192, 256, 384, 512]:
    print(f"  max_len {L:>3}: {100*(raw_lens > L).mean():.1f}% truncated")
print()

# ---------- tokenize the corpus once; vocabulary is fixed by the tokenizer, not fit on data ----------
t0 = time.time()
enc = tok(df.narrative.tolist(), truncation=True, max_length=CFG["max_len"],
          padding="max_length", return_tensors="np")
IDS = torch.from_numpy(enc["input_ids"].astype(np.int64))
Y = torch.from_numpy(le.transform(df.label).astype(np.int64))
print(f"tokenized {len(df):,} docs in {time.time()-t0:.1f}s -> {tuple(IDS.shape)}\n")
TOKENIZE_S = time.time() - t0
PAD_ID = tok.pad_token_id


class TextCNN(nn.Module):
    def __init__(self, vocab, emb_dim, widths, n_filters, n_classes, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb_dim, padding_idx=PAD_ID)
        self.convs = nn.ModuleList(
            [nn.Conv1d(emb_dim, n_filters, w) for w in widths])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(widths), n_classes)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        feats = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


def predict(model, ids, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            out.append(model(ids[i:i+bs]).argmax(1))
    return torch.cat(out).numpy()


def train_one(scheme):
    tr_idx = np.where(df[scheme].values == "train")[0]
    te_idx = np.where(df[scheme].values == "test")[0]

    # validation carved from TRAIN only; test is untouched until final scoring
    fit_idx, val_idx = train_test_split(
        tr_idx, test_size=CFG["val_frac"], random_state=SEED,
        stratify=Y.numpy()[tr_idx])

    print(f"===== {scheme}: fit {len(fit_idx):,} / val {len(val_idx):,} / test {len(te_idx):,} =====")

    Xfit, yfit = IDS[fit_idx], Y[fit_idx]
    Xval, yval = IDS[val_idx], Y[val_idx]

    # re-seed the global RNG per split: weight init and dropout both draw from it,
    # so without this the second split's result depends on how many epochs the
    # first split happened to run, and neither split is reproducible on its own
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    model = TextCNN(tok.vocab_size, CFG["emb_dim"], CFG["filter_widths"],
                    CFG["n_filters"], len(CLASSES), CFG["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    lossf = nn.CrossEntropyLoss()

    # train to convergence: stop when val macro-F1 has not improved by min_delta
    # for `patience` consecutive epochs, then restore the best checkpoint
    best_f1, best_state, curve, losses = -1.0, None, [], []
    best_epoch, stale = 0, 0
    t0 = time.time()
    for ep in range(1, CFG["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(Xfit), generator=g)
        tot = 0.0
        for i in range(0, len(perm), CFG["batch_size"]):
            b = perm[i:i+CFG["batch_size"]]
            opt.zero_grad()
            loss = lossf(model(Xfit[b]), yfit[b])
            loss.backward(); opt.step()
            tot += loss.item() * len(b)
        vp = predict(model, Xval)
        vf1 = f1_score(yval.numpy(), vp, average="macro", zero_division=0)
        curve.append(round(float(vf1), 4))
        losses.append(round(tot / len(perm), 4))
        improved = vf1 > best_f1 + CFG["min_delta"]
        print(f"  epoch {ep}  train_loss {tot/len(perm):.4f}  val_macroF1 {vf1:.4f}"
              + ("  <- best" if improved else f"  (stale {stale+1}/{CFG['patience']})"))
        if improved:
            best_f1, best_epoch, stale = vf1, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            # still keep the better checkpoint even if the gain is under min_delta
            if vf1 > best_f1:
                best_f1, best_epoch = vf1, ep
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            stale += 1
            if stale >= CFG["patience"]:
                print(f"  early stop: no val gain > {CFG['min_delta']} for "
                      f"{CFG['patience']} epochs")
                break
    epochs_run = len(curve)
    train_s = time.time() - t0 + TOKENIZE_S

    model.load_state_dict(best_state)
    t0 = time.time(); pred = predict(model, IDS[te_idx]); infer_s = time.time() - t0
    yte = Y.numpy()[te_idx]

    row = dict(scheme=scheme, model="textcnn (scratch emb)",
               accuracy=accuracy_score(yte, pred),
               macro_f1=f1_score(yte, pred, average="macro", zero_division=0),
               weighted_f1=f1_score(yte, pred, average="weighted", zero_division=0),
               train_s=round(train_s, 1),
               latency_ms_per_1k=round(1000 * infer_s / len(yte) * 1000, 1))
    print(f"  best epoch {best_epoch} (val macroF1 {best_f1:.4f})")
    print(f"  TEST acc {row['accuracy']:.4f}  macroF1 {row['macro_f1']:.4f}  "
          f"weightedF1 {row['weighted_f1']:.4f}\n")

    report = classification_report(yte, pred, target_names=CLASSES,
                                   zero_division=0, digits=3)
    per_class = pd.Series(f1_score(yte, pred, average=None, zero_division=0),
                          index=CLASSES)
    diag = dict(best_epoch=best_epoch, best_val_macro_f1=round(float(best_f1), 4),
                epochs_run=epochs_run,
                converged=epochs_run < CFG["max_epochs"],
                val_macro_f1_by_epoch=curve,
                train_loss_by_epoch=losses,
                peaked_early=best_epoch < epochs_run,
                declined_after_peak=bool(best_epoch < epochs_run
                                         and curve[-1] < best_f1 - 0.005))
    return row, report, per_class, diag


def logreg_per_class(scheme):
    """Recompute logreg per-class F1 for the tail comparison.

    results/arm1_per_class.txt holds the LightGBM report, not logreg, so the
    logreg tail numbers are derived here rather than read from that file.
    """
    tr, te = df[df[scheme] == "train"], df[df[scheme] == "test"]
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=10,
                          sublinear_tf=True, strip_accents="unicode")
    Xtr = vec.fit_transform(tr.narrative)
    lr = LogisticRegression(max_iter=1000).fit(Xtr, le.transform(tr.label))
    p = lr.predict(vec.transform(te.narrative))
    return pd.Series(f1_score(le.transform(te.label), p, average=None, zero_division=0),
                     index=CLASSES)


rows, reports, diags, tails = [], {}, {}, {}
for scheme in ["random_split", "temporal_split"]:
    row, report, per_class, diag = train_one(scheme)
    rows.append(row); reports[scheme] = report; diags[scheme] = diag
    tails[scheme] = pd.DataFrame({"textcnn_f1": per_class,
                                  "logreg_f1": logreg_per_class(scheme)})
    tails[scheme]["delta"] = tails[scheme].textcnn_f1 - tails[scheme].logreg_f1

res = pd.DataFrame(rows)
res.to_csv("results/arm4_textcnn.csv", index=False)

with open("results/arm4_per_class.txt", "w") as f:
    for scheme in reports:
        f.write(f"===== {scheme} =====\n{reports[scheme]}\n")
        f.write(f"--- per-class F1 vs tfidf+logreg ({scheme}) ---\n")
        f.write(tails[scheme].round(3).to_string() + "\n\n")

with open("results/arm4_textcnn.json", "w") as f:
    json.dump(dict(config=CFG, token_stats=TOKEN_STATS,
                   diagnostics=diags, results=rows), f, indent=2)

print("\n", res.to_string(index=False))
for scheme in reports:
    print(f"\n===== {scheme} =====\n{reports[scheme]}")
    print(f"--- per-class F1 vs tfidf+logreg ({scheme}) ---")
    print(tails[scheme].round(3).to_string())
