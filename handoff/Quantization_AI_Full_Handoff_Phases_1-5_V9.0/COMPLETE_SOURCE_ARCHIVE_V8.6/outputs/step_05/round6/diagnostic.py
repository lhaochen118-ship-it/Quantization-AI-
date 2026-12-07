import numpy as np, csv, pathlib
out=pathlib.Path(__file__).parent
# Synthetic gated FFN: not a trained network or a language model.
clips=[.50,.60,.70,.80,.90,1.,1.15]
def quant(w,c,b):
    k=2**(b-1)-1
    s=np.maximum(np.max(abs(w),axis=1,keepdims=True)*c/k,1e-12)
    s=s.astype(np.float16).astype(np.float64)
    return np.clip(np.rint(w/s),-k,k)*s

def silu(a): return a/(1+np.exp(-np.clip(a,-80,80)))
def mse(x):return np.mean(x*x)
rows=[]
for seed in range(10):
 for rho in [0.,.8]:
  for bit in [3,4]:
   rng=np.random.default_rng(seed)
   g=rng.normal(size=(64,32))/np.sqrt(32); u=rho*g+np.sqrt(1-rho*rho)*rng.normal(size=g.shape)/np.sqrt(32)
   d=rng.normal(size=(32,64))/8
   x=rng.normal(size=(1536,32)); x[:,0]*=3
   gc=x@g.T; uc=x@u.T; p=silu(gc)*uc; y=p@d.T
   gs=[x@quant(g,c,bit).T for c in clips]; us=[x@quant(u,c,bit).T for c in clips]
   # Calibration-only selection. Every arm uses same 49 pairs of legal fake-quant codes; no packing claim.
   ca=slice(0,512); dev=slice(512,None)
   candidates=[]
   for i,a in enumerate(gs):
    for j,b in enumerate(us):
     pp=silu(a)*b; dy=(pp-p)@d.T
     local=mse((a-gc)[ca])+mse((b-uc)[ca]); product=mse((pp-p)[ca]); output=mse(dy[ca]); loss=mse(dy[dev]);
     e1=(silu(a)-silu(gc))*uc; e2=silu(gc)*(b-uc); e3=(silu(a)-silu(gc))*(b-uc)
     assert np.max(abs((pp-p)-e1-e2-e3))<1e-10
     candidates.append((i,j,local,product,output,loss,mse(e3[dev])/(mse((pp-p)[dev])+1e-30)))
   for method,k in [('independent_local',2),('product',3),('block_output',4)]:
    a=min(candidates,key=lambda q:q[k]); rows.append([seed,rho,bit,method,clips[a[0]],clips[a[1]],a[5],a[6]])
with (out/'gated_ffn_diagnostic.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','weight_correlation','bits','selection_objective','gate_clip','up_clip','dev_output_mse','cross_term_energy_ratio']);w.writerows(rows)
for bit in [3,4]:
 for rho in [0.,.8]:
  r=[a for a in rows if a[1]==rho and a[2]==bit]; base=np.array([a[6] for a in r if a[3]=='independent_local'])
  for m in ['product','block_output']:
   v=np.array([a[6] for a in r if a[3]==m]); print(bit,rho,m,'win',sum(v<base-1e-12),'tie',sum(abs(v-base)<=1e-12),'mean_rel_gain',np.mean(1-v/base),'base',np.mean(base),'method',np.mean(v))
