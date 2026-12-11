# Follow-up: why does the plug-in K-FAC form fail for k/v? Per-token correlation of gradient energy and input energy.
import torch, sys, statistics as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download
import pandas as pd
torch.manual_seed(0); torch.set_num_threads(3)
MODEL="Qwen/Qwen3-0.6B-Base"; L=512
tok=AutoTokenizer.from_pretrained(MODEL); model=AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
p=hf_hub_download("Salesforce/wikitext","wikitext-2-raw-v1/train-00000-of-00001.parquet",repo_type="dataset")
ids=tok("\n\n".join(pd.read_parquet(p)["text"].tolist())[:2_000_000],return_tensors="pt").input_ids[0]
g=torch.Generator().manual_seed(1); starts=torch.randint(0,ids.numel()-L-1,(3,),generator=g)
lins={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and "lm_head" not in n}
X={}; R={n:[] for n in lins}
def fh(n):
    def h(m,i,o):
        X[n]=i[0].detach(); o.register_hook(lambda gr,n=n: bw(n,gr))
    return h
def bw(n,gr):
    x=X[n][0]; gg=gr[0]                      # [T,in], [T,out]
    ge=(gg**2).sum(-1); xe=(x**2).sum(-1)
    lg,lx=ge.clamp_min(1e-30).log(),xe.log()
    c=torch.corrcoef(torch.stack([lg,lx]))[0,1].item()
    # share of total exact energy sum_t ge*xe vs plug-in product (sum ge)(sum xe)/T
    ratio=((ge.sum()*xe.sum()/len(ge))/(ge*xe).sum()).item()
    R[n].append((c, ratio, (xe[0]/xe.sum()).item(), (ge[0]/ge.sum()).item()))
for n,m in lins.items(): m.register_forward_hook(fh(n))
for s in starts.tolist():
    seq=ids[s:s+L][None]; out=model(seq,labels=seq); out.loss.backward(); model.zero_grad(set_to_none=True)
mods={}
for n,v in R.items(): mods.setdefault(n.split(".")[-1],[]).extend(v)
print("module  corr(log g_t^2, log x_t^2)  plugin/exact  share_x_tok0  share_g_tok0")
for t,v in mods.items():
    print(f"{t:10s} {st.median(a[0] for a in v):+.3f}  {st.median(a[1] for a in v):.2f}  {st.median(a[2] for a in v):.3f}  {st.median(a[3] for a in v):.4f}")
