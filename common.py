import duckdb, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

PER_CLASS = 60

con = duckdb.connect("cfpb.duckdb", read_only=True)
df = con.sql("SELECT * FROM model_split").df()
tr = df[df.temporal_split == "train"]
te = df[df.temporal_split == "test"]
LABELS = sorted(df.label.unique())

# ---------- stratified eval set: >=60 per class, drawn from the temporal test set ----------
ev = pd.concat(
    [g.sample(min(len(g), PER_CLASS), random_state=42) for _, g in te.groupby("label")]
).reset_index(drop=True)
ev["doc_id"] = range(len(ev))

# ---------- logreg, scored on the SAME docs, for a like-for-like comparison ----------
vec = TfidfVectorizer(max_features=10000, ngram_range=(1,2), min_df=10, sublinear_tf=True)
Xtr = vec.fit_transform(tr.narrative)
lr = LogisticRegression(max_iter=1000).fit(Xtr, tr.label)

# logreg learned the training prior (credit reporting ~47% of train); the balanced
# eval set imposes a uniform prior, so downstream consumers subtract the log training
# prior before argmax
prior = tr.label.value_counts(normalize=True).reindex(lr.classes_).values
