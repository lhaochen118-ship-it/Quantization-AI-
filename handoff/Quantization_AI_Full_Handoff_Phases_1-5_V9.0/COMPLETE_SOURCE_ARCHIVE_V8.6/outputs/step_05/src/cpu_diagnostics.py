import os
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np, torch, itertools as it, json, csv, hashlib, time, sys, sklearn
from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.special import logsumexp, softmax
from torch import nn
R=Path(__file__).resolve().parents[1]/'raw_results'; R.mkdir(exist_ok=True)
torch.set_num_threads(1); torch.use_deterministic_algorithms(True); start=time.monotonic(); results=[]; pg=[]; cn=[]; sea=[]; hashes=[]; allplans=[]; pairsout=[]
def sha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def save(name,rows):
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
class Net(nn.Module):
 def __init__(self,d,k,res):
  super().__init__(); self.inp=nn.Linear(d,64); self.blocks=nn.ModuleList(nn.Linear(64,64) for _ in range(6)); self.out=nn.Linear(64,k); self.res=res
 def forward(self,x,w=None):
  h=torch.relu(self.inp(x))
  for i,l in enumerate(self.blocks):
   t=torch.relu(nn.functional.linear(h,l.weight if w is None else w[i],l.bias)); h=h+.4*t if self.res else t
  return self.out(h)
def train(x,y,k,res,s):
 torch.manual_seed(s); m=Net(x.shape[1],k,res); o=torch.optim.Adam(m.parameters(),lr=.003); g=torch.Generator().manual_seed(s); x=torch.tensor(x); y=torch.tensor(y)
 for _ in range(40):
  for i in torch.randperm(len(x),generator=g).split(128):
   o.zero_grad(); nn.functional.cross_entropy(m(x[i]),y[i]).backward(); o.step()
 return m.eval()
def q(w,b,g,clip=1.):
 a=w.detach().numpy(); v=a.reshape(64,64//g,g); mx=2**(b-1)-1; s=np.maximum(abs(v).max(-1)*clip/mx,1e-6).astype('<f2'); z=np.clip(np.rint(v/s.astype('f4')[...,None]),-mx,mx).astype('i2'); u=(z+mx).astype('u1').ravel(); pack=np.packbits(((u[:,None]>>np.arange(b))&1).ravel(),bitorder='little').tobytes(); sb=s.tobytes(); bits=np.unpackbits(np.frombuffer(pack,dtype='u1'),bitorder='little')[:len(u)*b].reshape(-1,b); d=(bits*2**np.arange(b)).sum(1).astype('i2')-mx; assert np.array_equal(d,z.ravel()); rec=(d.reshape(v.shape)*np.frombuffer(sb,dtype='<f2').astype('f4')[...,None].reshape(64,64//g,1)).reshape(64,64).astype('f4'); return torch.tensor(rec),len(pack)+len(sb)
def f(m,x,w=None):
 with torch.no_grad(): return m(torch.tensor(x),w).numpy().astype('f8')
def loss(z,y): return logsumexp(z,axis=1)-z[np.arange(len(y)),y]
def densebytes(m): return sum(p.numel()*p.element_size() for p in m.parameters())
def add(run,track,arm,metric,v): results.append(dict(run_id=run,track=track,arm=arm,metric=metric,value=float(v),scope='CPU_DIAGNOSTIC_ONLY'))
X,Y=load_digits(return_X_y=True); X=(X/16).astype('f4'); Y=Y.astype('i8')
for seed in [11,23,37]:
 tr,rem=train_test_split(np.arange(len(Y)),test_size=.4,random_state=seed,stratify=Y); ca,dv=train_test_split(rem,test_size=.5,random_state=seed+1,stratify=Y[rem]); assert not(set(tr)&set(ca) or set(tr)&set(dv) or set(ca)&set(dv)); hashes.append(dict(dataset='digits',seed=seed,train=sha(tr),cal=sha(ca),dev=sha(dv),n_train=len(tr),n_cal=len(ca),n_dev=len(dv)))
 for res in [False,True]:
  run=f'{"residual" if res else "plain"}-{seed}'; m=train(X[tr],Y[tr],10,res,seed); base=(4,32); lo=(4,16); hi=(8,32); g8=(4,8); cache=[{a:q(l.weight,*a) for a in [base,lo,hi,g8]} for l in m.blocks]; fixed=densebytes(m)-6*64*64*4
  def z(p,x): return f(m,x,[cache[i][a][0] for i,a in enumerate(p)])
  def cost(p): return fixed+sum(cache[i][a][1] for i,a in enumerate(p))
  yd=Y[dv]; yc=Y[ca]; dense=f(m,X[dv]); add(run,'PGRE','FP32','dev_NLL',loss(dense,yd).mean()); add(run,'PGRE','FP32','dev_accuracy',(dense.argmax(1)==yd).mean()); add(run,'PGRE','FP32','bytes',densebytes(m))
  P={tuple([g8]*6)}
  for alt in [lo,hi]:
   P.update(tuple(alt if v else base for v in mask) for mask in it.product([0,1],repeat=6))
  entries=[]
  for p in sorted(P):
   zz=z(p,X[dv]); e=dict(run_id=run,plan=str(p),bytes=cost(p),cal_NLL=loss(z(p,X[ca]),yc).mean(),dev_NLL=loss(zz,yd).mean(),dev_accuracy=(zz.argmax(1)==yd).mean(),global_plan=len(set(p))==1); entries.append(e); allplans.append(e)
  for a in [base,lo,hi,g8]:
   e=next(e for e in entries if e['plan']==str(tuple([a]*6)))
   for k in ['dev_NLL','dev_accuracy','bytes']: add(run,'PGRE',str(a),k,e[k])
  for B in [cost([lo]*6),cost([g8]*6),(cost([base]*6)+cost([hi]*6))//2]:
   G=min([e for e in entries if e['global_plan'] and e['bytes']<=B],key=lambda e:e['cal_NLL']); L=min([e for e in entries if not e['global_plan'] and e['bytes']<=B],key=lambda e:e['cal_NLL']); O=min([e for e in entries if e['bytes']<=B],key=lambda e:e['dev_NLL']); C=min([G,L],key=lambda e:e['cal_NLL']); pg.append(dict(run_id=run,budget=B,global_plan=G['plan'],local_plan=L['plan'],global_bytes=G['bytes'],local_bytes=L['bytes'],global_dev_NLL=G['dev_NLL'],local_dev_NLL=L['dev_NLL'],delta=G['dev_NLL']-L['dev_NLL'],global_regret=G['dev_NLL']-O['dev_NLL'],chosen_regret=C['dev_NLL']-O['dev_NLL']))
  def zz(t,x): return z([hi if i in t else base for i in range(6)],x)
  pairs=list(it.combinations(range(6),2)); triples=list(it.combinations(range(6),3)); rng=np.random.default_rng(seed); sel=[pairs[i] for i in rng.choice(len(pairs),8,replace=False)]; z0=zz([],X[ca]); ds=[zz([i],X[ca])-z0 for i in range(6)]; r={p:zz(p,X[ca])-z0-ds[p[0]]-ds[p[1]] for p in sel}; sc={p:loss(z0+ds[p[0]]+ds[p[1]]+v,yc).mean()-loss(z0+ds[p[0]]+ds[p[1]],yc).mean() for p,v in r.items()}; actual=np.array([loss(zz(t,X[ca]),yc).mean() for t in triples]); dev=np.array([loss(zz(t,X[dv]),yd).mean() for t in triples]); pred={k:[] for k in ['vector_additive','vector_pair','loss_pair']}
  for j,t in enumerate(triples):
   a=z0+sum(ds[i] for i in t); keys=[p for p in sel if set(p)<=set(t)]; l=loss(a,yc).mean(); pred['vector_additive'].append(l); pred['vector_pair'].append(loss(a+sum((r[p] for p in keys),start=np.zeros_like(a)),yc).mean()); pred['loss_pair'].append(l+sum(sc[p] for p in keys)); cn.append(dict(run_id=run,plan=str(t),cal_actual=actual[j],dev_actual=dev[j],**{k:v[-1] for k,v in pred.items()}))
  for name,v in pred.items():
   add(run,'CNRG',name,'cal_plan_RMSE',np.sqrt(np.mean((np.array(v)-actual)**2))); add(run,'CNRG',name,'dev_regret',dev[np.argmin(v)]-dev.min()); add(run,'CNRG',name,'profiling_forwards',7 if name=='vector_additive' else 15)
  direct=rng.choice(20,15,replace=False); add(run,'CNRG','direct_15','dev_regret',dev[direct[np.argmin(actual[direct])]]-dev.min()); add(run,'CNRG','direct_15','profiling_forwards',15)
for seed in [11,23,37]:
 rng=np.random.default_rng(seed); run=f'sea-{seed}'
 def data(n,shift):
  x=rng.normal(size=(n,16)).astype('f4'); x[:,0]+=shift; y=(x[:,0]+.6*x[:,1]+.3*x[:,2]>0).astype('i8')+2*(x[:,3]-.7*x[:,4]>0).astype('i8'); U=np.eye(4)[y]; eq=abs(x[:,5])<.2; U[np.where(eq)[0],y[eq]^1]=1; return x,y,U
 xt,yt,ut=data(2400,0); xc,yc,uc=data(600,.1); xd,yd,ud=data(800,.5); hashes.append(dict(dataset='synthetic_actions',seed=seed,train=sha(xt),cal=sha(xc),dev=sha(xd),n_train=len(xt),n_cal=len(xc),n_dev=len(xd))); bad=rng.random(len(yt))<.2; yt[bad]=(yt[bad]+1)%4; m=train(xt,yt,4,True,seed); z0=f(m,xc); a0=z0.argmax(1); p0=softmax(z0,axis=1); a0d=f(m,xd).argmax(1); s0=uc[np.arange(len(uc)),a0]; s0d=ud[np.arange(len(ud)),a0d]; D=uc-s0[:,None]; E=[]; vals=[]
 for a,b in it.product([.60,.75,.90,1.],repeat=2):
  w=[q(l.weight,3,32,a if i<3 else b) for i,l in enumerate(m.blocks)]; z=f(m,xc,[v[0] for v in w]); zd=f(m,xd,[v[0] for v in w]); p=softmax(z,axis=1); ac=z.argmax(1); ad=zd.argmax(1); sd=ud[np.arange(len(ud)),ad]; e=dict(run_id=run,clip_first=a,clip_last=b,bytes=densebytes(m)-6*64*64*4+sum(v[1] for v in w),signed=-np.mean(np.sum(p*D,1)),unsigned=np.mean(np.sum(p*abs(D),1)),KL=np.mean(np.sum(p0*(np.log(p0+1e-100)-np.log(p+1e-100)),1)),flip=np.mean(ac!=a0),dev_success=sd.mean(),dev_harm=np.mean(sd<s0d),dev_help=np.mean(sd>s0d),dev_equiv_flip=np.mean((ad!=a0d)&(sd==s0d))); E.append(e); sea.append(e); vals.append(sd)
 assert len({e['bytes'] for e in E})==1; add(run,'SEA','FP32','dev_success',s0d.mean()); ids={a:min(range(16),key=lambda i:E[i][a]) for a in ['signed','unsigned','KL','flip']}; ids['RTN']=15
 for a,i in ids.items():
  for k in ['dev_success','dev_harm','dev_help','dev_equiv_flip','bytes']: add(run,'SEA',a,k,E[i][k])
  d=vals[ids['signed']]-vals[i]; rr=np.random.default_rng(seed); ci=np.quantile(d[rr.integers(0,len(d),(2000,len(d)))].mean(1),[.025,.975]); pairsout.append(dict(run_id=run,control=a,signed_candidate=ids['signed'],control_candidate=i,delta_success=d.mean(),ci_low=ci[0],ci_high=ci[1]))
for name,rows in [('metrics.csv',results),('pgre_budget_comparison.csv',pg),('pgre_all_plans.csv',allplans),('cnrg_all_triples.csv',cn),('sea_candidates.csv',sea),('sea_paired_comparison.csv',pairsout),('split_hashes.csv',hashes)]: save(name,rows)
summary=dict(scope='CPU_ONLY_NOT_LLM_PILOT',seeds=[11,23,37],wall_seconds=time.monotonic()-start,torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,python=sys.version,gpu_available=torch.cuda.is_available(),gpu_hours=0,metric_rows=len(results),pgre_plans=len(allplans),cnrg_triples=len(cn),sea_candidates=len(sea),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()); (R/'run_summary.json').write_text(json.dumps(summary,indent=2)); print(summary)
