import numpy as np, csv, json, pathlib
P=pathlib.Path(__file__).parent

def q(x,s,L): return np.clip(np.rint(x/s),-L,L)*s

def dataset(rng,n,k,sc,mode):
 x=rng.normal(size=(n,k))*sc
 if mode=='shift': x[:,::3]*=3; x[:,1::3]*=.45
 if mode=='tail':
  ix=rng.random((n,k))<.035; x+=ix*rng.normal(size=(n,k))*sc*8
 return x

def candidates(a,b,L,lo=.25,hi=4):
 # a = abs(X)/sA; b = abs(W)/sW. Only transitions within clipped range.
 h=np.arange(L)+.5
 u=h[None,:]/np.maximum(a[:,None],1e-300)
 v=b[:,None]/h[None,:]
 z=np.unique(np.r_[lo,hi,u.ravel(),v.ravel()]); z=z[(z>=lo)&(z<=hi)]
 return np.unique(np.r_[z,np.sqrt(z[:-1]*z[1:]),1.])

def loss(Y,W,X,d,sa,sw,L):
 return np.mean((Y-q(X*d,sa,L)@q(W/d,sw,L).T)**2)

def fit(X,W,sa,sw,L,method):
 Y=X@W.T; d=np.ones(X.shape[1]); count=0
 for sweep in range(2):
  for j in range(len(d)):
   A=q(X*d,sa,L); B=q(W/d,sw,L); R=Y-A@B.T+np.outer(A[:,j],B[:,j])
   if method=='event': z=candidates(abs(X[:,j])/sa,abs(W[:,j])/sw[:,0],L)
   else: z=np.geomspace(.25,4,17 if method=='grid17' else 257)
   z=np.unique(np.r_[z,d[j]])
   U=q(X[:,j,None]*z[None,:],sa,L); V=q(W[:,j,None]/z[None,:],sw,L)
   # objective = ||R||^2 -2 u^T R v + ||u||^2 ||v||^2
   val=-2*np.sum(U*(R@V),axis=0)+np.sum(U*U,axis=0)*np.sum(V*V,axis=0)
   count+=len(z); best=val.min(); ix=np.flatnonzero(val<=best+1e-10*max(1,abs(best))); d[j]=z[ix[np.argmin(abs(np.log(z[ix]/d[j])))]]
 return d,count

rows=[]; checks=[]
for seed in range(24):
 rng=np.random.default_rng(seed); k=12; out=10; sc=np.exp(rng.uniform(-1.3,1.3,k)); W=rng.normal(size=(out,k))/np.sqrt(k)*np.exp(rng.uniform(-.8,.8,k))
 X=dataset(rng,48,k,sc,'same'); Xv=dataset(rng,256,k,sc,'same'); Xs=dataset(rng,256,k,sc,'shift'); Xt=dataset(rng,256,k,sc,'tail')
 for bits in (3,4):
  L=2**(bits-1)-1; sa=np.quantile(abs(X),.985)/L; sw=np.quantile(abs(W),.98,axis=1,keepdims=True)/L
  for name in ('identity','balance','grid17','grid257','event'):
   if name=='identity': d=np.ones(k); ne=0
   elif name=='balance':
    d=np.sqrt((np.sqrt(np.mean(W*W,axis=0))/np.maximum(np.sqrt(np.mean(X*X,axis=0)),1e-12))); d=np.clip(d/np.exp(np.mean(np.log(d))),.25,4); ne=0
   else: d,ne=fit(X,W,sa,sw,L,name)
   err=np.max(abs(X@W.T-(X*d)@(W/d).T)); assert err<1e-10
   for mode,Z in [('fit',X),('iid',Xv),('shift',Xs),('tail',Xt)]:
    Y=Z@W.T; mse=loss(Y,W,Z,d,sa,sw,L); base=loss(Y,W,Z,np.ones(k),sa,sw,L); rows.append(dict(seed=seed,bits=bits,method=name,regime=mode,mse=mse,ratio=mse/base,evals=ne,fp_error=err))
   if name=='event': checks.append(loss(X@W.T,W,X,d,sa,sw,L)<=loss(X@W.T,W,X,np.ones(k),sa,sw,L)+1e-10)
with (P/'synthetic_results.csv').open('w') as f:
 wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
summary=[]
for b in (3,4):
 for m in ('identity','balance','grid17','grid257','event'):
  for r in ('fit','iid','shift','tail'):
   a=[x for x in rows if (x['bits'],x['method'],x['regime'])==(b,m,r)]; v=np.array([x['ratio'] for x in a]); summary.append(dict(bits=b,method=m,regime=r,mean=float(v.mean()),median=float(np.median(v)),win_rate=float((v<1).mean()),mean_evals=float(np.mean([x['evals'] for x in a]))))
assert all(checks)
(P/'summary.json').write_text(json.dumps({'n_records':len(rows),'monotonic_vs_identity':int(sum(checks)),'max_fp_error':float(max(x['fp_error'] for x in rows)),'summary':summary},indent=2))
for x in summary:
 if x['method'] in ('grid17','grid257','event','balance'): print(x)
