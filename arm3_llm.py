import os, json, time, numpy as np, pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
from sklearn.metrics import f1_score, accuracy_score, classification_report
from common import tr, LABELS, ev, vec, lr, prior

MODEL, MODEL2, BATCH, MAX_CHARS = "gemini-3.6-flash", "gemini-3.1-flash-lite", 60, 800
ev.to_csv("results/llm_eval_set.csv", index=False)
print(f"eval set {len(ev)} docs\n{ev.label.value_counts()}\n")

t0 = time.time(); lr_pred = lr.predict(vec.transform(ev.narrative)); lr_s = time.time()-t0

t0 = time.time()
logp = lr.predict_log_proba(vec.transform(ev.narrative))
lr_pred_adj = lr.classes_[(logp - np.log(prior)).argmax(1)]
lr_adj_s = time.time() - t0

# ---------- prompts ----------
LABEL_BLOCK = "\n".join(f"- {l}" for l in LABELS)
SYSTEM = f"""You route US consumer finance complaints to one product category.
Choose exactly one label per complaint, copied verbatim from this list:
{LABEL_BLOCK}

Return ONLY a JSON array, one object per complaint, no other text:
[{{"doc_id": <int>, "label": "<exact label>"}}]"""

shots = pd.concat(
    [g.sample(2, random_state=7) for _, g in tr.groupby("label")]
).reset_index(drop=True)
FEWSHOT = "Examples:\n" + "\n\n".join(
    f"COMPLAINT: {r.narrative[:600]}\nLABEL: {r.label}" for r in shots.itertuples())

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def run(mode, model):
    path = f"results/llm_{mode}_{model}.jsonl"
    usage_path = f"results/usage_{mode}_{model}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["doc_id"] for l in open(path)}
    todo = ev[~ev.doc_id.isin(done)]
    print(f"{mode} ({model}): {len(done)} cached, {len(todo)} to fetch")

    with open(path, "a") as f, open(usage_path, "a") as uf:
        for i in range(0, len(todo), BATCH):
            chunk = todo.iloc[i:i+BATCH]
            body = "\n\n".join(f"doc_id: {r.doc_id}\nCOMPLAINT: {r.narrative[:MAX_CHARS]}"
                               for r in chunk.itertuples())
            prompt = SYSTEM + ("\n\n" + FEWSHOT if mode == "fewshot" else "") + \
                     "\n\nClassify these complaints:\n\n" + body
            for attempt in range(5):
                try:
                    t0 = time.time()
                    r = client.models.generate_content(
                        model=model, contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json", temperature=0,
                            thinking_config=types.ThinkingConfig(thinking_budget=0)))
                    sec = time.time() - t0
                    u = r.usage_metadata
                    uf.write(json.dumps({"tok_in": u.prompt_token_count, "tok_out": u.candidates_token_count,
                                         "sec": round(sec, 2), "n_docs": len(chunk)}) + "\n")
                    uf.flush()
                    got = set()
                    for o in json.loads(r.text):
                        did = int(o["doc_id"]); got.add(did)
                        f.write(json.dumps({"doc_id": did, "label": str(o["label"]).strip()}) + "\n")
                    missing = set(chunk.doc_id) - got
                    if missing:
                        print(f"  WARNING: {len(missing)} docs missing from response")
                    f.flush(); break
                except Exception as e:
                    print(f"  retry {attempt+1}: {type(e).__name__}: {e}")
                    if "429" not in str(e) and "RESOURCE_EXHAUSTED" not in str(e):
                        raise
                    time.sleep(6 * (attempt + 1))
            time.sleep(4)   # free-tier rate limit
            print(f"  {min(i+BATCH, len(todo))}/{len(todo)}", end="\r")

def score(mode, model):
    pred = {json.loads(l)["doc_id"]: json.loads(l)["label"] for l in open(f"results/llm_{mode}_{model}.jsonl")}
    p = ev.doc_id.map(pred)
    invalid = (~p.isin(LABELS)) | p.isna()
    p = p.where(~invalid, "INVALID")

    tok_in = tok_out = 0; wall = 0.0
    usage_path = f"results/usage_{mode}_{model}.jsonl"
    if os.path.exists(usage_path):
        for l in open(usage_path):
            u = json.loads(l)
            tok_in += u["tok_in"]; tok_out += u["tok_out"]; wall += u["sec"]

    return dict(model=f"llm {mode} ({model})", accuracy=accuracy_score(ev.label, p),
                macro_f1=f1_score(ev.label, p, average="macro", labels=LABELS, zero_division=0),
                invalid_rate=invalid.mean(), tokens_in=tok_in, tokens_out=tok_out,
                sec_per_1k_docs=round(wall/len(ev)*1000, 1)), p

rows = [dict(model="tfidf + logreg", accuracy=accuracy_score(ev.label, lr_pred),
             macro_f1=f1_score(ev.label, lr_pred, average="macro", labels=LABELS, zero_division=0),
             invalid_rate=0.0, tokens_in=0, tokens_out=0,
             sec_per_1k_docs=round(lr_s/len(ev)*1000, 1)),
        dict(model="tfidf + logreg (prior-corrected)", accuracy=accuracy_score(ev.label, lr_pred_adj),
             macro_f1=f1_score(ev.label, lr_pred_adj, average="macro", labels=LABELS, zero_division=0),
             invalid_rate=0.0, tokens_in=0, tokens_out=0,
             sec_per_1k_docs=round(lr_adj_s/len(ev)*1000, 1))]
RUNS_TODAY = [
    # ("zeroshot", MODEL),   # gemini-3.6-flash: quota-exhausted for today, re-enable after daily reset
    # ("fewshot", MODEL),    # gemini-3.6-flash: quota-exhausted for today, re-enable after daily reset
    ("zeroshot", MODEL2),
]
for mode, model in RUNS_TODAY:
    run(mode, model)
    r, p = score(mode, model)
    rows.append(r)
    print(f"\n=== {mode} ({model}) ===\n", classification_report(ev.label, p, labels=LABELS, zero_division=0, digits=3))

out = pd.DataFrame(rows); out.to_csv("results/arm3_results.csv", index=False)
print("\n", out.to_string(index=False))
print("\n=== tfidf + logreg (raw) ===\n", classification_report(ev.label, lr_pred, labels=LABELS, zero_division=0, digits=3))
print("\n=== tfidf + logreg (prior-corrected) ===\n", classification_report(ev.label, lr_pred_adj, labels=LABELS, zero_division=0, digits=3))