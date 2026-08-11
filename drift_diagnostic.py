import duckdb, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

df = duckdb.connect("cfpb.duckdb", read_only=True).sql("SELECT * FROM model_split").df()
TARGET = "Money transfer, virtual currency, or money service"

tr = df[(df.temporal_split == "train") & (df.label == TARGET)]
te = df[(df.temporal_split == "test")  & (df.label == TARGET)]
print(f"train docs {len(tr):,}  test docs {len(te):,}")

# diagnostic only — fitting on both periods is deliberate here, we need a shared vocabulary
vec = TfidfVectorizer(max_features=5000, min_df=5, stop_words="english")
vec.fit(pd.concat([tr.narrative, te.narrative]))

d = pd.DataFrame({
    "term":  vec.get_feature_names_out(),
    "train": np.asarray(vec.transform(tr.narrative).mean(0)).ravel(),
    "test":  np.asarray(vec.transform(te.narrative).mean(0)).ravel(),
})
d["lift"] = (d.test + 1e-6) / (d.train + 1e-6)
d.to_csv("results/drift_terms_money_transfer.csv", index=False)

# require the term to actually appear in both periods before ranking
mask = (d.train > 1e-4) & (d.test > 1e-4)
d["abs_diff"] = d.test - d.train
print(d[mask].nlargest(20, "abs_diff")[["term","train","test","abs_diff"]].to_string(index=False))
print(d.nlargest(20, "train").assign(gone=lambda x: x.test == 0)[["term","train","test","gone"]].to_string(index=False))