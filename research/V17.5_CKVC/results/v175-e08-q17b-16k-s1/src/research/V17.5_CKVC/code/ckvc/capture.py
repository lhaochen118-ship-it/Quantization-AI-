"""Capture post-RoPE queries, cached keys and values per layer through the transformers AttentionInterface.
The capture wraps SDPA, so the model's own output is unchanged; `parity` records max |ours - sdpa| on sample rows."""
import torch

_STORE = {"on": False, "layers": {}, "scaling": None}


def _capture_fn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    out, w = sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
    if _STORE["on"]:
        _STORE["layers"][module.layer_idx] = {"q": query[0].detach().float().cpu(), "k": key[0].detach().float().cpu(),
                                              "v": value[0].detach().float().cpu(),
                                              "o": out[0].detach().float().cpu() if _STORE.get("keep_o") else None}
        _STORE["scaling"] = float(scaling if scaling is not None else module.scaling)
    return out, w


def register():
    from transformers import AttentionInterface
    AttentionInterface.register("ckvc_capture", _capture_fn)
    return "ckvc_capture"


@torch.no_grad()
def run(model, ids, keep_o=False):
    _STORE.update(on=True, layers={}, keep_o=keep_o)
    dev = next(model.parameters()).device
    x = torch.tensor([ids], device=dev)
    out = model(x, use_cache=False, logits_to_keep=0)
    _STORE["on"] = False
    lg = out.logits[0, :-1]
    del out
    # QR-G02: chunked NLL, avoid a full [T, vocab] fp32 log_softmax copy (OOM on 16 GB with 128k vocab)
    nll = torch.cat([torch.nn.functional.cross_entropy(lg[i:i + 256].float(), x[0, 1 + i:1 + i + 256], reduction="none")
                     for i in range(0, lg.shape[0], 256)])
    del lg
    return _STORE["layers"], _STORE["scaling"], nll.cpu()


def attn_parity(layer, scaling, n_rows=8):
    """recompute softmax(qK^T)V for a few rows of head 0 from the captured tensors and compare with SDPA output"""
    q, k, v, o = layer["q"], layer["k"], layer["v"], layer["o"]
    if o is None:
        return None
    hq, T, d = q.shape
    g = hq // k.shape[0]
    rows = torch.linspace(0, T - 1, n_rows).long()
    err = 0.0
    for h in (0, hq - 1):
        lg = (q[h, rows] @ k[h // g].T) * scaling
        lg = lg.masked_fill(torch.arange(T)[None, :] > rows[:, None], float("-inf"))
        y = torch.softmax(lg, -1) @ v[h // g]
        ref = o[rows, h]           # sdpa output layout [T, hq, d]
        err = max(err, float((y - ref).abs().max() / ref.abs().max().clamp_min(1e-12)))
    return err
