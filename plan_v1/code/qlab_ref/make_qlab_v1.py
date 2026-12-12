"""Builds qlab_v1.py from the pinned upstream by exact string patches (each must apply exactly once)."""
import pathlib
src = (pathlib.Path(__file__).parent / "qlab_upstream.py").read_text()
P = []
# 1. per-layer linear groups (Qwen3.5 hybrid: Gated DeltaNet layers + full-attention layers)
P.append(('''def configure_arch(model):''', '''LIN_ATTN_GROUPS = [["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b"],
                   ["linear_attn.out_proj"], ["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]


def layer_groups(layer):
    """plan V1 patch: linear groups of THIS decoder layer (hybrid models mix layer types)."""
    return LIN_ATTN_GROUPS if hasattr(layer, "linear_attn") else LINEAR_GROUPS


def configure_arch(model):'''))
P.append(('''    for li, layer in enumerate(decoder_layers(model)):
        lin = {n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        if lin != set(LINEAR_NAMES):''', '''    for li, layer in enumerate(decoder_layers(model)):
        lin = {n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        if lin != {n for g in layer_groups(layer) for n in g}:'''))
P.append(('''            for group in LINEAR_GROUPS:
                mods = [get_sub(layer, n) for n in group]
                accs = [HessAcc(mods[0].in_features, dev)]''', '''            for group in layer_groups(layer):
                mods = [get_sub(layer, n) for n in group]
                accs = [HessAcc(mods[0].in_features, dev)]'''))
P.append(('''            accs = [HessAcc(get_sub(layer, g[0]).in_features, dev) for g in LINEAR_GROUPS]
            handles = _hook_groups(layer, LINEAR_GROUPS, accs, cur)''', '''            LG = layer_groups(layer)
            accs = [HessAcc(get_sub(layer, g[0]).in_features, dev) for g in LG]
            handles = _hook_groups(layer, LG, accs, cur)'''))
P.append(('''            for gi, group in enumerate(LINEAR_GROUPS):
                per_group_fn(li, group, [get_sub(layer, n) for n in group], accs[gi].get())''', '''            for gi, group in enumerate(LG):
                per_group_fn(li, group, [get_sub(layer, n) for n in group], accs[gi].get())'''))
# 2. AWQ for Qwen3.5: zero-centred RMSNorm (y = x_hat * (1 + w)) and Gated-DeltaNet token mixer
P.append(('''    if mt not in ("llama", "qwen2", "qwen3", "mistral"):''', '''    if mt not in ("llama", "qwen2", "qwen3", "mistral", "qwen3_5_text", "qwen3_5"):'''))
P.append(('''            at, mlp = layer.self_attn, layer.mlp
            lin = {"q": at.q_proj, "k": at.k_proj, "v": at.v_proj, "o": at.o_proj,
                   "gate": mlp.gate_proj, "up": mlp.up_proj, "down": mlp.down_proj}''', '''            lin = _awq_lin(layer)
            at, mlp = getattr(layer, "self_attn", None) or layer.linear_attn, layer.mlp
            LA = hasattr(layer, "linear_attn")'''))
P.append(('''                                   pin_memory=False) for k in ("q", "o", "gate", "down")}''', '''                                   pin_memory=False) for k in (("q", "o", "gate", "down") if not LA else ("qkv", "out", "gate", "down"))}'''))
P.append(('''                   for k in ("q", "o", "gate", "down")]''', '''                   for k in (("q", "o", "gate", "down") if not LA else ("qkv", "out", "gate", "down"))]'''))
P.append(('''            plan = [("ln_in", [lin["q"], lin["k"], lin["v"]], "q", at, True)]
            if lin["v"].weight.shape == lin["o"].weight.shape:
                plan.append(("v", [lin["o"]], "o", lin["o"], False))''', '''            if LA:   # out_proj follows a gated RMSNorm inside the mixer: no foldable predecessor -> no scale (clip only)
                plan = [("ln_in", [lin["qkv"], lin["z"], lin["a"], lin["b"]], "qkv", at, "lin")]
            else:
                plan = [("ln_in", [lin["q"], lin["k"], lin["v"]], "q", at, True)]
                if lin["v"].weight.shape == lin["o"].weight.shape:
                    plan.append(("v", [lin["o"]], "o", lin["o"], False))'''))
P.append(('''            for k, fk in (("v", "q"), ("o", "o"), ("gate", "gate"), ("up", "gate"), ("down", "down")):   # auto_clip (skip q, k)''',
          '''            clips = (("z", "qkv"), ("out", "out"), ("gate", "gate"), ("up", "gate"), ("down", "down")) if LA else \\
                (("v", "q"), ("o", "o"), ("gate", "gate"), ("up", "gate"), ("down", "down"))
            for k, fk in clips:   # auto_clip (skip q, k; for Gated DeltaNet skip qkv, a, b which feed the recurrence)'''))
P.append(('''def _run_block(block, x, kw, is_attn):
    out = block(hidden_states=x, position_embeddings=kw.get("position_embeddings"),
                attention_mask=kw.get("attention_mask")) if is_attn else block(x)''', '''def _run_block(block, x, kw, is_attn):
    if is_attn == "lin":
        out = block(hidden_states=x, attention_mask=None)
        return out[0] if isinstance(out, (tuple, list)) else out
    out = block(hidden_states=x, position_embeddings=kw.get("position_embeddings"),
                attention_mask=kw.get("attention_mask")) if is_attn else block(x)'''))
P.append(('''            ln.weight.data.copy_((ln.weight.data.float() / scd.to(ln.weight.device)).to(ln.weight.dtype))''',
          '''            if type(ln).__name__ == "Qwen3_5RMSNorm":   # y = x_hat * (1 + w): fold s into (1 + w)
                ln.weight.data.copy_(((1.0 + ln.weight.data.float()) / scd.to(ln.weight.device) - 1.0).to(ln.weight.dtype))
            else:
                ln.weight.data.copy_((ln.weight.data.float() / scd.to(ln.weight.device)).to(ln.weight.dtype))'''))
P.append(('''def _awq_lin(layer):
    at, mlp = layer.self_attn, layer.mlp''', '''def _awq_lin(layer):
    if hasattr(layer, "linear_attn"):
        la, mlp = layer.linear_attn, layer.mlp
        return {"qkv": la.in_proj_qkv, "z": la.in_proj_z, "a": la.in_proj_a, "b": la.in_proj_b, "out": la.out_proj,
                "gate": mlp.gate_proj, "up": mlp.up_proj, "down": mlp.down_proj}
    at, mlp = layer.self_attn, layer.mlp'''))
for a, b in P:
    n = src.count(a)
    assert n == 1, (n, a[:80])
    src = src.replace(a, b)
(pathlib.Path(__file__).parent / "qlab_v1.py").write_text("# GENERATED by make_qlab_v1.py from qlab_upstream.py (see PROVENANCE.txt). Do not edit.\n" + src)
print("patched", len(P))
