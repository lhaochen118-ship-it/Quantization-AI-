"""E10 (package "e10", D-176-29): behavioural evaluation of the all-linear quantized model (eall protocol).
Zero-shot (loglik scoring, lm-eval-harness conventions): ARC-Easy, ARC-Challenge (acc_norm), HellaSwag (acc_norm),
PIQA (acc_norm), WinoGrande-xl (partial scoring, acc), BoolQ (acc). GSM8K 4-shot greedy exact match (same prompt
format and parser as V17.5 E05). Every method sees the same item subsample (fixed by cfg["item_seed"]); prompts are
locked here and never tuned on results. Records are per item so the analysis can pair methods."""
import glob
import json
import os
import random
import re
import time

import torch

from cellguard.e2 import log, windows
from cellguard.eall import fit_all, install_all

INPUT_ROOT = "/kaggle/input"


def _pq(name):
    import pandas as pd
    roots = [INPUT_ROOT, os.environ.get("QR_EVAL_LOCAL", "/nonexistent")]
    for r in roots:
        f = glob.glob(os.path.join(r, "**", name), recursive=True)
        if f:
            return pd.read_parquet(f[0])
    raise FileNotFoundError(name)


def _hs_pre(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


def load_tasks(n, seed):
    """-> {task: [ {id, ctxs:[str]|ctx:str, conts:[str], gold:int, norm:bool} ]}"""
    T = {}
    for nm, f in (("arc_easy", "arc_easy_test.parquet"), ("arc_challenge", "arc_challenge_test.parquet")):
        d = _pq(f)
        items = []
        for _, r in d.iterrows():
            labels = list(r["choices"]["label"])
            if r["answerKey"] not in labels:
                continue
            items.append({"id": r["id"], "ctx": f"Question: {r['question']}\nAnswer:",
                          "conts": [" " + c for c in r["choices"]["text"]], "gold": labels.index(r["answerKey"]),
                          "norm": True})
        T[nm] = items
    d = _pq("hellaswag_val.parquet")
    T["hellaswag"] = [{"id": f"hs{r['ind']}", "ctx": _hs_pre(r["activity_label"] + ": " + r["ctx_a"] + " " +
                                                               r["ctx_b"].capitalize()),
                       "conts": [" " + _hs_pre(e) for e in r["endings"]], "gold": int(r["label"]), "norm": True}
                      for _, r in d.iterrows()]
    d = _pq("piqa_val.parquet")
    T["piqa"] = [{"id": f"pq{i}", "ctx": f"Question: {r['goal']}\nAnswer:", "conts": [" " + r["sol1"], " " + r["sol2"]],
                  "gold": int(r["label"]), "norm": True} for i, (_, r) in enumerate(d.iterrows())]
    d = _pq("boolq_val.parquet")
    T["boolq"] = [{"id": f"bq{i}", "ctx": f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:",
                   "conts": [" no", " yes"], "gold": int(bool(r["answer"])), "norm": False}
                  for i, (_, r) in enumerate(d.iterrows())]
    d = _pq("winogrande_xl_val.parquet")
    wg = []
    for i, (_, r) in enumerate(d.iterrows()):
        k = r["sentence"].index("_")
        wg.append({"id": f"wg{i}", "ctxs": [r["sentence"][:k] + r["option1"], r["sentence"][:k] + r["option2"]],
                   "cont": " " + r["sentence"][k + 1:].strip(), "gold": int(r["answer"]) - 1})
    T["winogrande"] = wg
    out = {}
    for k, items in T.items():
        rng = random.Random(seed + sum(map(ord, k)))
        idx = sorted(rng.sample(range(len(items)), min(n, len(items))))
        out[k] = [items[i] for i in idx]
    return out


@torch.no_grad()
def _loglik(model, tok, ctx, cont, dev, maxlen=2048):
    a = tok(ctx, add_special_tokens=False)["input_ids"]
    b = tok(cont, add_special_tokens=False)["input_ids"]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    ids = (bos + a + b)[-maxlen:]
    x = torch.tensor([ids], device=dev)
    lp = torch.log_softmax(model(x, use_cache=False).logits[0, :-1].float(), -1)
    tgt = x[0, 1:]
    nb = len(b)
    return float(lp[-nb:].gather(1, tgt[-nb:, None]).sum())


def score_item(model, tok, it, dev):
    if "ctxs" in it:                    # winogrande partial scoring
        s = [_loglik(model, tok, c, it["cont"], dev) for c in it["ctxs"]]
    else:
        s = [_loglik(model, tok, it["ctx"], c, dev) for c in it["conts"]]
        if it["norm"]:
            s = [v / max(1, len(c)) for v, c in zip(s, it["conts"])]
    return int(max(range(len(s)), key=lambda i: s[i]) == it["gold"])


def gsm_items(n, seed, shots=4):
    tr, te = _pq_gsm("train"), _pq_gsm("test")
    rng = random.Random(seed)
    fs = rng.sample(range(len(tr)), shots)
    head = "".join(f"Question: {tr.iloc[i]['question']}\nAnswer: {tr.iloc[i]['answer']}\n\n" for i in fs)
    idx = sorted(rng.sample(range(len(te)), n))
    return [{"id": f"gsm{i}", "prompt": head + f"Question: {te.iloc[i]['question']}\nAnswer:",
             "gold": te.iloc[i]["answer"].split("####")[-1].strip().replace(",", "")} for i in idx]


def _pq_gsm(split):
    import pandas as pd
    import lmio
    return pd.read_parquet(lmio.find_asset(f"openai__gsm8k/main/{split}-00000-of-00001.parquet"))


def gsm_pred(text):
    t = text.split("Question:")[0]
    m = re.findall(r"####\s*(-?[\d,\.]+)", t)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", t)
    return m[-1].replace(",", "").rstrip(".") if m else None


@torch.no_grad()
def gsm_one(model, tok, it, dev, max_new):
    x = tok(it["prompt"], return_tensors="pt").input_ids.to(dev)
    o = model.generate(x, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id,
                       stop_strings=["Question:"], tokenizer=tok)
    text = tok.decode(o[0, x.shape[1]:], skip_special_tokens=True)
    p = gsm_pred(text)
    return int(p is not None and p == it["gold"]), p


def run_e10(cfg, model, tok, meta, out, dev, t0):
    tasks = load_tasks(cfg["zs_n"], cfg["item_seed"])
    gsm = gsm_items(cfg["gsm_n"], cfg["item_seed"]) if cfg["gsm_n"] else []
    meta["n_items"] = {k: len(v) for k, v in tasks.items()} | {"gsm8k": len(gsm)}
    log("E10 items", meta["n_items"])
    w, _ = windows(cfg, tok, cfg["seed"])
    plan = fit_all(cfg, model, w["web"], meta, out, dev, t0, methods=set(cfg["methods"]) - {"fp"})
    runs = ([("fp", None)] if "fp" in cfg["methods"] else []) + sorted(plan, key=lambda k: (k[1], cfg["methods"].index(k[0])))
    recs = []
    for mname, bits in runs:
        if time.time() - t0 > cfg["time_budget_s"]:
            meta["truncated"] = f"time budget at {mname} W{bits}"
            break
        hooks = install_all(model, plan[(mname, bits)], (1 << (bits - 1)) - 1) if bits else []
        try:
            for tk, items in tasks.items():
                for it in items:
                    recs.append({"method": mname, "bits": bits, "task": tk, "id": it["id"],
                                 "correct": score_item(model, tok, it, dev)})
            for it in gsm:
                c, p = gsm_one(model, tok, it, dev, cfg["gsm_new"])
                recs.append({"method": mname, "bits": bits, "task": "gsm8k", "id": it["id"], "correct": c, "pred": p})
        finally:
            for h in hooks:
                h.remove()
        acc = {tk: round(sum(r["correct"] for r in recs if r["method"] == mname and r["bits"] == bits and
                             r["task"] == tk) / max(1, len(v)), 3) for tk, v in list(tasks.items()) + [("gsm8k", gsm)]}
        log(f"E10 {mname} W{bits} {acc} ({time.time() - t0:.0f}s)")
        json.dump(recs, open(os.path.join(out, "e10_records.json"), "w"))
    json.dump(recs, open(os.path.join(out, "e10_records.json"), "w"))
