import sys, re
sys.path.insert(0, "/home/user/Quantization-AI-/research/V17.5_CKVC/code")
src = open("ckvc/e4.py").read()
muts = {
 "no_diag_patch": ('patch = self.method != "bf16"', 'patch = False'),
 "future_proxy": ('pre = torch.arange(max(0, e - self.n_prefix), e, device=st.q.device)',
                  'pre = torch.arange(max(0, e - self.n_prefix), min(e + 4, st.q.shape[1]), device=st.q.device)'),
 "close_early": ('nc_new = st.n // self.B', 'nc_new = (st.n + 1) // self.B'),
}
import types
for name, (a, b) in muts.items():
    assert a in src, name
    mod = types.ModuleType("ckvc.e4"); mod.__file__ = "ckvc/e4.py"
    exec(compile(src.replace(a, b), "ckvc/e4.py", "exec"), mod.__dict__)
    sys.modules["ckvc.e4"] = mod
    import ckvc; ckvc.e4 = mod
    import importlib
    if "ckvc.test_e4" in sys.modules: del sys.modules["ckvc.test_e4"]
    t = importlib.import_module("ckvc.test_e4")
    res = []
    for k in ("test_fast_equals_slow_reference_and_streaming", "test_causal_invariance"):
        try:
            getattr(t, k)(); res.append((k, "PASS"))
        except Exception as ex:
            res.append((k, "FAIL " + str(ex)[:80]))
    print(name, res, flush=True)
