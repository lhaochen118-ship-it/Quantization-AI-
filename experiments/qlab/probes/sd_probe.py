import os, sys, tempfile, torch
os.environ["QLAB_OUT"] = tempfile.mkdtemp()
H = "/home/user/Quantization-AI-/experiments/qlab/release"
G = {"__name__": "x"}; exec(compile(open(H+"/qlab.py").read()+"\n"+open(H+"/jobs.py").read(), "q", "exec"), G)
torch.manual_seed(0)
x = torch.randn(1, 4, 512, 128)
x[..., :4] *= 20          # outlier channels (as in real keys)
x[:, :, 0] *= 30          # attention-sink token
for meth in ["tok", "sd"]:
    for b in [2, 3, 4]:
        q = G["kv_quant"](x, meth, b, 128, 8)
        err = (q - x)[:, :, :512]
        rel = (err.norm(dim=-1) / x.norm(dim=-1))
        print(meth, b, "median rel err %.3f  p99 %.3f  max %.3f" % (rel.median(), rel.quantile(.99), rel.max()), "tok0-3:", [round(float(v),2) for v in rel[0,0,:4]])
