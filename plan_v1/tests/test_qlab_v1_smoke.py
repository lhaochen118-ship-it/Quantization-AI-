"""Smoke tests of the patched qlab (qlab_v1) on tiny random Llama and Qwen3.5-hybrid models (CPU, fp32).
QL-T3: every supported architecture must run end to end before any Kaggle push."""
import sys, pathlib, json, copy
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code" / "qlab_ref"))
import pytest
import torch
import qlab_v1 as Q
from transformers import AutoModelForCausalLM, LlamaConfig
from transformers.models.qwen3_5 import configuration_qwen3_5 as C35

CFG35 = pathlib.Path(__file__).resolve().parent / "fixtures" / "qwen35_4b_config.json"


def tiny(arch):
    torch.manual_seed(0)
    if arch == "llama":
        cfg = LlamaConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=3, num_attention_heads=4,
                          num_key_value_heads=2, vocab_size=512, max_position_embeddings=512)
        m = AutoModelForCausalLM.from_config(cfg)
    else:
        full = C35.Qwen3_5Config(**json.load(open(CFG35)))
        tc = full.text_config
        for k, v in dict(hidden_size=128, num_hidden_layers=4, intermediate_size=256, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
                         linear_key_head_dim=32, linear_value_head_dim=32, vocab_size=512).items():
            setattr(tc, k, v)
        tc.layer_types = tc.layer_types[:4]
        m = AutoModelForCausalLM.from_config(full)
        with torch.no_grad():   # zero-init norms make (1+w) trivial; randomise to test the AWQ fold
            for n, p in m.named_parameters():
                if n.endswith("layernorm.weight"):
                    p.normal_(0, 0.3)
    m = m.float().eval(); m.config.use_cache = False
    Q.configure_arch(m)
    return m


@pytest.fixture(params=["llama", "qwen35"])
def model(request):
    return tiny(request.param)


def samples(n=4, T=64):
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, 512, (T,), generator=g) for _ in range(n)]


@torch.no_grad()
def test_layerwise_replay_matches_forward(model):
    s = samples(2)
    ref = model(s[0].view(1, -1), output_hidden_states=True).hidden_states
    cache = Q.capture_layer0_inputs(model, s, "cpu")
    hs, kw = cache[0]
    for li, layer in enumerate(Q.decoder_layers(model)):
        hs = Q.run_layer(layer, hs, kw)
        if li < len(Q.decoder_layers(model)) - 1:
            assert torch.allclose(hs, ref[li + 1], atol=1e-4), li


@torch.no_grad()
def test_awq_scale_fold_is_exact(model):
    x = samples(1)[0].view(1, -1)
    y0 = model(x).logits
    m2 = copy.deepcopy(model)
    for layer in Q.decoder_layers(m2):
        lin = Q._awq_lin(layer)
        names = ["qkv", "z", "a", "b"] if "qkv" in lin else ["q", "k", "v"]
        sc = torch.rand(lin[names[0]].in_features) + 0.5
        Q._awq_apply(layer, lin, ("s", "ln_in", names, sc))
        sc2 = torch.rand(lin["gate"].in_features) + 0.5
        Q._awq_apply(layer, lin, ("s", "ln_post", ["gate", "up"], sc2))
        sc3 = torch.rand(lin["down"].in_features) + 0.5
        Q._awq_apply(layer, lin, ("s", "up", ["down"], sc3))
    assert torch.allclose(m2(x).logits, y0, atol=1e-4)


def test_rtn_gptq_awq_run_and_change_weights(model):
    s = samples(4)
    w = Q.eval_windows = None
    base = copy.deepcopy(model)
    ppl0 = Q.eval_ppl(model, s, "cpu", return_per_window=False)

    def gq(li, names, mods, H):
        b = [torch.full((m.out_features,), 4) for m in mods]
        return Q.gptq_group(mods, H, b, group=32, act_order=True)
    Q.sequential_quantize(model, s, gq, "cpu")
    ppl_g = Q.eval_ppl(model, s, "cpu", return_per_window=False)
    assert torch.isfinite(torch.tensor(ppl_g)) and ppl_g != ppl0
    m3 = copy.deepcopy(base)
    Q.awq_transform(m3, s, 4, 32, "cpu", chunk=2)
    for layer in Q.decoder_layers(m3):
        for g in Q.layer_groups(layer):
            for n in g:
                mod = Q.get_sub(layer, n)
                mod.weight.data.copy_(Q.awq_pseudo_quantize(mod.weight.data, 4, 32))
    ppl_a = Q.eval_ppl(m3, s, "cpu", return_per_window=False)
    assert torch.isfinite(torch.tensor(ppl_a))
