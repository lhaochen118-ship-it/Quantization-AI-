"""V17.5 package E05: task-level checks of the streaming quantized KV cache (same cache semantics as e4.Stream).

Paired prompts across methods (bf16 / rtn / ckvc_mix by default), greedy decoding with the streaming cache (one token
per forward after the prompt; tiles close and are encoded exactly as in E04).
  niah     synthetic passkey retrieval: C4-validation filler of total length T, the sentence "The pass key is NNNNN."
           inserted at a relative depth, question at the end; correct iff the 5 digits appear in the first n_new tokens.
  gsm8k    k-shot GSM8K (shots from train, questions from test), greedy up to max_new tokens with early stop at the next
           "Question:"; exact match of the final number vs "#### x".
  wiki     teacher-forced NLL on wikitext-2 test windows (domain shift vs C4), dNLL vs bf16 on positions >= B.
Records: per prompt/window and method (paired by prompt id). No tuning on these sets."""
import os, sys, json, time, random, re, traceback
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "..", "shared"))
from ckvc import e4  # noqa: E402
import lmio  # noqa: E402

log = e4.log


@torch.no_grad()
def decode(model, prompt_ids, stream, max_new, stop=None):
    hs = e4.hidden(model, torch.tensor(prompt_ids), stream)
    tok = int(e4.logits_last(model, hs).argmax())
    gen = [tok]
    while len(gen) < max_new and not (stop and stop(gen)):
        hs = e4.hidden(model, [tok], stream)
        tok = int(e4.logits_last(model, hs).argmax())
        gen.append(tok)
    return gen


def niah_prompts(tok, cfg, seed):
    rng = random.Random(seed)
    filler = []
    for w in lmio.concat_docs("validation", cfg["niah_filler_windows"], max(cfg["niah_lengths"]), tok, seed + 50):
        filler += w[1]
    q = tok("\nWhat is the pass key? The pass key is", add_special_tokens=False)["input_ids"]
    out = []
    for T in cfg["niah_lengths"]:
        for depth in cfg["niah_depths"]:
            for r in range(cfg["niah_keys"]):
                key = str(rng.randrange(10000, 99999))
                needle = tok(f" The pass key is {key}. Remember it. {key} is the pass key. ",
                             add_special_tokens=False)["input_ids"]
                n_fill = T - len(needle) - len(q)
                off = rng.randrange(0, len(filler) - n_fill)
                f = filler[off:off + n_fill]
                cut = int(depth * n_fill)
                out.append({"id": f"niah-{T}-{depth}-{r}", "T": T, "depth": depth, "key": key,
                            "ids": f[:cut] + needle + f[cut:] + q})
    return out


def gsm8k_prompts(tok, cfg, seed):
    import pandas as pd
    tr = pd.read_parquet(lmio.find_asset("openai__gsm8k/main/train-00000-of-00001.parquet"))
    te = pd.read_parquet(lmio.find_asset("openai__gsm8k/main/test-00000-of-00001.parquet"))
    rng = random.Random(seed)
    shots = rng.sample(range(len(tr)), cfg["gsm_shots"])
    head = "".join(f"Question: {tr.question[i]}\nAnswer: {tr.answer[i]}\n\n" for i in shots)
    qs = rng.sample(range(len(te)), cfg["gsm_n"])
    return [{"id": f"gsm-{i}", "gold": te.answer[i].split("####")[-1].strip().replace(",", ""),
             "ids": tok(head + f"Question: {te.question[i]}\nAnswer:", add_special_tokens=False)["input_ids"]}
            for i in qs]


def gsm_pred(text):
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.split("Question:")[0])
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def wiki_windows(tok, cfg, seed):
    import pandas as pd
    df = pd.read_parquet(lmio.find_asset("Salesforce__wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"))
    ids = tok("".join(df.text), add_special_tokens=False)["input_ids"]
    T = cfg["seqlen"]
    starts = list(range(0, len(ids) - T, T))
    random.Random(seed).shuffle(starts)
    return [{"id": f"wiki-{s}", "ids": ids[s:s + T]} for s in sorted(starts[:cfg["wiki_n"]])]


def run(cfg):
    t0 = time.time()
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed); random.seed(seed)
    dev = "cuda" if (cfg.get("device") == "cuda" and torch.cuda.is_available()) else "cpu"
    meta = {"cfg": cfg, "env": lmio.env_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    attn = e4.register()
    model, tok, prov = lmio.load_model(cfg["model"], dtype="float32", device=dev, attn=attn)
    meta["model"] = prov
    methods = cfg["methods"]
    if any(m.startswith("ckvc_mix") for m in methods):
        dd = lmio.concat_docs("train", cfg["n_dict_docs"], cfg["dict_len"], tok, seed + 7)
        e4._BANK["bank"] = e4.build_bank(model, [(x[0], x[1]) for x in dd], cfg["dict_per_doc"], seed)
    runs = [(m, None) for m in methods if m == "bf16"] + [(m, tuple(b)) for m in methods if m != "bf16"
                                                        for b in cfg["bitpairs"]]
    recs = []
    eos = tok.eos_token_id

    def flush():
        meta["elapsed_s"] = round(time.time() - t0, 1)
        json.dump(recs, open(os.path.join(out, "e05_records.json"), "w"))
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)

    tasks = []
    if "niah" in cfg["tasks"]:
        tasks += [("niah", p) for p in niah_prompts(tok, cfg, seed)]
    if "gsm8k" in cfg["tasks"]:
        tasks += [("gsm8k", p) for p in gsm8k_prompts(tok, cfg, seed)]
    if "wiki" in cfg["tasks"]:
        tasks += [("wiki", p) for p in wiki_windows(tok, cfg, seed)]
    meta["n_prompts"] = {k: sum(1 for t in tasks if t[0] == k) for k in cfg["tasks"]}
    log("prompts", meta["n_prompts"])
    B = cfg["tile"]
    for ti, (task, p) in enumerate(tasks):
        ref = None
        for m, bp in runs:
            tr = time.time()
            st = e4._mk(cfg, m, bp)
            rec = {"task": task, "id": p["id"], "method": m, "bp": e4._tag(m, bp), "n_prompt": len(p["ids"])}
            if task == "niah":
                gen = decode(model, p["ids"], st, cfg["niah_new"])
                text = tok.decode(gen)
                rec.update(T=p["T"], depth=p["depth"], correct=int(p["key"] in text), out=text[:60])
            elif task == "gsm8k":
                stop = lambda g: (eos is not None and g[-1] == eos) or "Question:" in tok.decode(g[-8:])  # noqa: E731
                gen = decode(model, p["ids"], st, cfg["gsm_new"], stop)
                text = tok.decode(gen)
                pred = gsm_pred(text)
                rec.update(correct=int(pred is not None and pred == p["gold"]), pred=pred, gold=p["gold"],
                           n_gen=len(gen))
            else:
                nll = e4.teacher_forced(model, torch.tensor(p["ids"]), st)
                rec["nll_closed"] = float(nll[B:].mean())
                if m == "bf16":
                    ref = rec["nll_closed"]
                rec["dnll_closed"] = rec["nll_closed"] - ref if ref is not None else None
            fz = [float(r["frozen"].mean()) for r in st.tile_log if r.get("frozen") is not None]
            if fz:
                rec["frozen_frac"] = round(sum(fz) / len(fz), 4)
            rec["wall_s"] = round(time.time() - tr, 2)
            recs.append(rec)
        if ti % 5 == 4:
            flush()
            log(f"{ti + 1}/{len(tasks)} ({time.time() - t0:.0f}s)")
        if time.time() - t0 > cfg["time_budget_s"]:
            meta["truncated"] = f"time budget after {ti + 1} prompts"
            break
    flush()
    log("DONE", meta["elapsed_s"])


DEFAULT = {"seqlen": 2048, "tile": 64, "vgroup": 32, "n_prefix": 64, "window": 1, "sweeps": 3, "n_dict": 64,
           "n_dict_docs": 4, "dict_len": 1024, "dict_per_doc": 64, "methods": ["bf16", "rtn", "ckvc_mix"],
           "bitpairs": [[2, 2], [2, 3]], "tasks": ["niah", "gsm8k", "wiki"], "niah_lengths": [2048, 4096],
           "niah_depths": [0.1, 0.5, 0.9], "niah_keys": 3, "niah_new": 12, "niah_filler_windows": 6,
           "gsm_shots": 4, "gsm_n": 40, "gsm_new": 200, "wiki_n": 8, "device": "cpu", "time_budget_s": 8 * 3600}

if __name__ == "__main__":
    cfg = dict(DEFAULT)
    cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    try:
        run(cfg)
    except Exception:
        traceback.print_exc()
        print("CKVC_JOB_FAILED", flush=True)
        sys.exit(2)
