"""F1 — serialized-bytes audit of public quantized checkpoints (CPU, headers only, no weight download).

For each checkpoint we read the safetensors JSON headers (HTTP range requests) or the GGUF tensor-info table and
sum the EXACT stored bytes of every tensor that belongs to a decoder linear layer (codes, scales, zero-points,
g_idx/perm, global scales, codebooks...). eff_bpw = bytes*8 / (#weights of those linears in the BF16 base model).
Preregistered gate (plan_v2/PLAN_V2.md §F1): the accounting direction is worth a paper only if (a) declared vs
serialized differs by >= 0.02 bpw for some family AND (b) two methods published as the SAME nominal bits differ by
>= 0.10 serialized bpw (enough to flip quality rankings at 2-4 bits). Otherwise it becomes a protocol section only.
"""
import csv, io, json, re, struct, sys, time, urllib.request

BASE = dict(L=32, h=4096, kv=1024, inter=14336)  # Llama-3.1-8B
N_LIN = BASE["L"] * (2 * BASE["h"] * BASE["h"] + 2 * BASE["kv"] * BASE["h"] + 3 * BASE["inter"] * BASE["h"])
LIN = re.compile(r"(layers|blk)\.\d+\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down|qkv_proj|gate_up_proj)")
HF = "https://huggingface.co"


def get(url, rng=None):
    req = urllib.request.Request(url, headers={"User-Agent": "qv1-f1-audit"})
    if rng: req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    for k in range(4):
        try:
            return urllib.request.urlopen(req, timeout=60).read()
        except Exception as e:
            if k == 3: raise
            time.sleep(3 * (k + 1))


def files(repo, rev):
    d = json.loads(get(f"{HF}/api/models/{repo}/tree/{rev}?recursive=1"))
    return {f["path"]: f.get("size", 0) for f in d if f["type"] == "file"}


def st_header(repo, rev, fn):
    url = f"{HF}/{repo}/resolve/{rev}/{fn}"
    n = struct.unpack("<Q", get(url, (0, 7)))[0]
    return json.loads(get(url, (8, 8 + n - 1)))


def audit_safetensors(repo, rev):
    fs = files(repo, rev)
    shards = [f for f in fs if f.endswith(".safetensors")]
    lin = tot = 0; kinds = {}
    for fn in shards:
        for name, t in st_header(repo, rev, fn).items():
            if name == "__metadata__": continue
            b = t["data_offsets"][1] - t["data_offsets"][0]
            tot += b
            if LIN.search(name):
                lin += b
                k = name.rsplit(".", 1)[-1]; kinds[k] = kinds.get(k, 0) + b
    return lin, tot, kinds, sum(fs[f] for f in shards)


def audit_gguf(repo, rev, fn):
    import gguf
    url = f"{HF}/{repo}/resolve/{rev}/{fn}"
    buf = get(url, (0, 16 * 2**20 - 1))  # tensor-info table sits in the first MBs
    open("/tmp/_f1.gguf", "wb").write(buf)
    # parse tensor infos manually via gguf reader on a truncated file: reader needs data; use field parsing
    r = gguf.GGUFReader.__new__(gguf.GGUFReader)
    try:
        rd = gguf.GGUFReader("/tmp/_f1.gguf")
        tens = [(t.name, int(t.n_bytes)) for t in rd.tensors]
    except Exception:
        tens = parse_gguf_infos(buf)
    lin = sum(b for n, b in tens if LIN.search(n)); tot = sum(b for _, b in tens)
    kinds = {}
    return lin, tot, kinds, None


def parse_gguf_infos(buf):
    """Minimal GGUF v3 parser for KV + tensor infos (enough for sizes)."""
    import gguf
    from gguf.constants import GGML_QUANT_SIZES
    o = 4 + 4
    nt, nkv = struct.unpack_from("<QQ", buf, o); o += 16
    def rstr(o):
        n = struct.unpack_from("<Q", buf, o)[0]; return buf[o + 8:o + 8 + n].decode(), o + 8 + n
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def rval(t, o):
        if t == 8: return rstr(o)
        if t == 9:
            at, n = struct.unpack_from("<IQ", buf, o); o += 12
            for _ in range(n): _, o = rval(at, o)
            return None, o
        return None, o + SZ[t]
    for _ in range(nkv):
        _, o = rstr(o); t = struct.unpack_from("<I", buf, o)[0]; o += 4; _, o = rval(t, o)
    out = []
    for _ in range(nt):
        name, o = rstr(o); nd = struct.unpack_from("<I", buf, o)[0]; o += 4
        dims = struct.unpack_from("<" + "Q" * nd, buf, o); o += 8 * nd
        ty = struct.unpack_from("<I", buf, o)[0]; o += 4 + 8
        n = 1
        for d in dims: n *= d
        bs, ts = GGML_QUANT_SIZES[gguf.GGMLQuantizationType(ty)]
        out.append((name, n // bs * ts))
    return out


CHECKPOINTS = json.load(open(sys.argv[1]))
rows = []
for c in CHECKPOINTS:
    try:
        if c.get("gguf"):
            lin, tot, kinds, fsize = audit_gguf(c["repo"], c.get("rev", "main"), c["gguf"])
        else:
            lin, tot, kinds, fsize = audit_safetensors(c["repo"], c.get("rev", "main"))
        eff = lin * 8 / N_LIN
        rows.append({"family": c["family"], "label": c["label"], "repo": c["repo"], "rev": c.get("rev", "main"),
                     "file": c.get("gguf", ""), "declared_bits": c["declared"], "serialized_linear_bpw": round(eff, 4),
                     "delta_bpw": round(eff - c["declared"], 4), "linear_bytes": lin, "all_tensor_bytes": tot,
                     "tensor_kinds": json.dumps({k: round(v * 8 / N_LIN, 4) for k, v in sorted(kinds.items())})})
        print(f'{c["label"]:<34} declared {c["declared"]:<5} serialized {eff:.4f} bpw', flush=True)
    except Exception as e:
        print("FAIL", c["label"], repr(e)[:200], flush=True)
        rows.append({"family": c["family"], "label": c["label"], "repo": c["repo"], "rev": c.get("rev", "main"), "file": c.get("gguf", ""),
                     "declared_bits": c["declared"], "serialized_linear_bpw": "", "delta_bpw": "", "linear_bytes": "", "all_tensor_bytes": "", "tensor_kinds": f"ERROR {e!r}"[:200]})
    time.sleep(1)
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
