import os, sys, json, tempfile, runpy, torch
QL = "" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "qlab") + ""; sys.path.insert(0, QL)
import transformers as T
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=["tokenizer*", "vocab.json", "merges.txt"])
tok = T.AutoTokenizer.from_pretrained(p)
from test_v15 import build_ns
with tempfile.TemporaryDirectory() as d:
    ns = build_ns(d)
    cfgm = T.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048)
    torch.manual_seed(0); model = T.Qwen3ForCausalLM(cfgm).eval(); model.config.use_cache = False
    def fake_load(name, dtype=None, device=None, attn="sdpa"):
        ns["configure_arch"](model)
        ns["PROV"]["model"] = {"name": name, "revision": "tiny", "dtype": "fp32"}
        return model, tok
    ns["load_model"] = fake_load
    g = torch.Generator().manual_seed(1)
    ns["eval_windows_wikitext"] = lambda t, L: [torch.randint(0, 1000, (L,), generator=g) for _ in range(2)]
    ns["eval_windows_c4"] = lambda t, L, nsamples=256: [torch.randint(0, 1000, (L,), generator=g) for _ in range(2)]
    cal = ns["calib_gsm8k"](tok, 3, 128, seed=0); assert len(cal) == 3 and all(c.numel() == 128 for c in cal)
    print("calib sample:", tok.decode(cal[0][:60])[:200].replace("\n", " | "))
    cfg = {"job": "wq", "model": "tiny-gsm", "target": [3, 32], "seqlen": 128, "nsamples": 4, "fisher_samples": 2,
           "seed": 0, "tier_group": 32, "variants": ["gptq", "tier_row_fisher_234"], "calib": "gsm8k",
           "gsm_eval": 3, "gsm_max_new": 8}
    ns["job_wq"](cfg)
    rows = [json.loads(l) for l in open(os.path.join(d, "results.jsonl"))]
    for r in rows: print(r["tag"], r.get("gsm8k"))
    assert all("gsm8k" in r for r in rows if not r["tag"].startswith("rtn")), rows
    print(sorted(f for f in os.listdir(d) if f.startswith("gsm_")))
print("GSM SMOKE OK")
