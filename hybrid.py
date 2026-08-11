import json, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from common import lr, vec, prior, ev

adj  = lr.predict_log_proba(vec.transform(ev.narrative)) - np.log(prior)
e    = np.exp(adj - adj.max(1, keepdims=True))
conf = (e / e.sum(1, keepdims=True)).max(1)          # max posterior after correction
lr_p = lr.classes_[adj.argmax(1)]

llm = {json.loads(l)["doc_id"]: json.loads(l)["label"]
       for l in open("results/llm_zeroshot_gemini-3.1-flash-lite.jsonl")}
llm_p = ev.doc_id.map(llm).values
order = np.argsort(conf)                              # least confident first

rows = []
for frac in [0, .05, .1, .15, .2, .3, .4, .5, .75, 1.0]:
    k = int(frac * len(ev))
    h = lr_p.copy(); h[order[:k]] = llm_p[order[:k]]
    rows.append(dict(llm_share=frac,
                     macro_f1=round(f1_score(ev.label, h, average="macro", zero_division=0), 4),
                     sec_per_1k=round(0.2 + frac * 67.4, 1)))
out = pd.DataFrame(rows); out.to_csv("results/hybrid_frontier.csv", index=False)
print(out.to_string(index=False))