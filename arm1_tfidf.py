import duckdb, numpy as np, pandas as pd, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, classification_report
import lightgbm as lgb

con = duckdb.connect("cfpb.duckdb", read_only=True)
df = con.sql("SELECT * FROM model_split").df()

rows, reports = [], {}

for scheme in ["random_split", "temporal_split"]:
    tr = df[df[scheme] == "train"]
    te = df[df[scheme] == "test"]
    print(f"\n===== {scheme}: train {len(tr):,} / test {len(te):,} =====")

    # ---- vectoriser fit on TRAIN ONLY ----
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=10,
                      sublinear_tf=True, strip_accents="unicode")
    
    t0 = time.time()
    Xtr = vec.fit_transform(tr.narrative)
    Xte = vec.transform(te.narrative)
    vec_s = time.time() - t0

    le = LabelEncoder().fit(df.label)
    ytr, yte = le.transform(tr.label), le.transform(te.label)

    def record(name, pred, train_s, infer_s):
        r = dict(scheme=scheme, model=name,
                 accuracy=accuracy_score(yte, pred),
                 macro_f1=f1_score(yte, pred, average="macro", zero_division=0),
                 weighted_f1=f1_score(yte, pred, average="weighted", zero_division=0),
                 train_s=round(train_s, 1),
                 latency_ms_per_1k=round(1000 * infer_s / len(yte) * 1000, 1))
        rows.append(r)
        print(f"{name:24} acc {r['accuracy']:.4f}  macroF1 {r['macro_f1']:.4f}")
        return r

    # ---- baseline: always predict the training-majority class ----
    maj = np.bincount(ytr).argmax()
    record("majority baseline", np.full(len(yte), maj), 0, 0)

    # ---- linear baseline ----
    t0 = time.time(); lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    lr_train = time.time() - t0
    t0 = time.time(); p_lr = lr.predict(Xte); lr_inf = time.time() - t0
    record("tfidf + logistic reg", p_lr, lr_train + vec_s, lr_inf)

    # ---- LightGBM ----
    t0 = time.time()
    gbm = lgb.LGBMClassifier(objective="multiclass", num_class=len(le.classes_),
                         n_estimators=150, learning_rate=0.15, num_leaves=31,
                         max_bin=63, colsample_bytree=0.3, min_child_samples=20,
                         force_col_wise=True, n_jobs=-1, verbose=-1).fit(Xtr, ytr)
    gbm_train = time.time() - t0
    t0 = time.time(); p_gbm = gbm.predict(Xte); gbm_inf = time.time() - t0
    record("tfidf + lightgbm", p_gbm, gbm_train + vec_s, gbm_inf)

    reports[scheme] = classification_report(yte, p_gbm, target_names=le.classes_,
                                            zero_division=0, digits=3)
    np.save(f"results/proba_lgbm_{scheme}.npy", gbm.predict_proba(Xte))
    te[["complaint_id", "label"]].to_csv(f"results/test_ids_{scheme}.csv", index=False)

res = pd.DataFrame(rows)
res.to_csv("results/arm1_results.csv", index=False)
print("\n", res.to_string(index=False))

with open("results/arm1_per_class.txt", "w") as f:
    for k, v in reports.items():
        f.write(f"===== {k} =====\n{v}\n\n")
print(reports["temporal_split"])

from sklearn.metrics import f1_score as f1
import re
rnd = re.search(r"===== random_split =====\n(.*?)\n\n", open("results/arm1_per_class.txt").read(), re.S)
# simpler: recompute both and diff
per = {}
for scheme in ["random_split", "temporal_split"]:
    te = df[df[scheme] == "test"]
    p = np.load(f"results/proba_lgbm_{scheme}.npy").argmax(1)
    per[scheme] = pd.Series(f1(le.transform(te.label), p, average=None, zero_division=0),
                            index=le.classes_)
delta = pd.DataFrame(per).assign(delta=lambda d: d.temporal_split - d.random_split)
delta.sort_values("delta").to_csv("results/per_class_delta.csv")
print(delta.sort_values("delta").round(3))