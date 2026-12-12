# Dùng: python popcell_toy.py <đường dẫn diagnostic.py của handoff V17.6>
import numpy as np, sys
src=open(__import__("sys").argv[1]).read().split("rows=[]")[0]
ns={'__file__':'/tmp/x.py'}; exec(src, ns)
q, dataset, loss = ns['q'], ns['dataset'], ns['loss']
from math import erf
def smooth_u(x, z, sa, L, sig, nq=9):
    # E over multiplicative noise x*(1+sig*e), Gauss-Hermite nodes
    t, w = np.polynomial.hermite_e.hermegauss(nq); w = w/w.sum()
    return sum(wi*q(x[...,None]*z*(1+sig*ti), sa, L)[...,0] if False else wi*q(x*(1+sig*ti)*z, sa, L) for ti,wi in zip(t,w))
def fit(X,W,sa,sw,L,mode,K=257,kappa=2.0,sig=0.1,folds=2,rng=None):
    n,k=X.shape; d=np.ones(k); Y=X@W.T; zs=np.geomspace(.25,4,K)
    for sweep in range(2):
        for j in range(k):
            A=q(X*d,sa,L); B=q(W/d,sw,L); Rj=Y-A@B.T+np.outer(A[:,j],B[:,j])
            z=np.unique(np.r_[zs,d[j]])
            V=q(W[:,j,None]/z[None,:],sw,L)                 # [out,K]
            if mode=='smooth':
                U=np.stack([smooth_u(X[:,j],zz,sa,L,sig) for zz in z],1)
                # E||r - u v||^2 = ||r||^2 -2 E[u] r.v + E[u^2]||v||^2
                U2=np.stack([smooth_u(X[:,j],zz,sa,L,sig,) for zz in z],1)  # approx E[u]^2 (ignores var) -> use exact E[u^2]:
                t,w=np.polynomial.hermite_e.hermegauss(9); w=w/w.sum()
                U2=np.stack([sum(wi*q(X[:,j]*(1+sig*ti)*zz,sa,L)**2 for ti,wi in zip(t,w)) for zz in z],1)
                per=-2*U*(Rj@V)+U2*np.sum(V*V,0)
            else:
                U=q(X[:,j,None]*z[None,:],sa,L)
                per=-2*U*(Rj@V)+U*U*np.sum(V*V,0)              # per-token loss minus ||r||^2  [n,K]
            cur=np.argmin(abs(z-d[j]))
            if mode in('emp','smooth'):
                val=per.mean(0); c=np.argmin(val)
            elif mode=='lcb':
                g=per[:,[cur]]-per                              # per-token gain vs current
                lcb=g.mean(0)-kappa*g.std(0,ddof=1)/np.sqrt(n); c=np.argmax(lcb)
                if lcb[c]<=0: c=cur
            elif mode=='xfit':
                idx=rng.permutation(n); a,b=idx[:n//2],idx[n//2:]
                ca=np.argmin(per[a].mean(0)); cb=np.argmin(per[b].mean(0))
                # cross-fitted: pick candidate whose held-out mean (averaged over the two directions) is best among {ca,cb,cur}
                cand=np.unique([ca,cb,cur]); ho=[(per[b,cc].mean()+per[a,cc].mean())/2 if False else (per[b,cc].mean() if cc==ca else 0)+(per[a,cc].mean() if cc==cb else 0) for cc in cand]
                sc={cc:[] for cc in cand}
                sc.setdefault(ca,[]).append(per[b,ca].mean()); sc.setdefault(cb,[]).append(per[a,cb].mean())
                base=per[:,cur].mean()
                best=min(((np.mean(v),cc) for cc,v in sc.items() if v), default=(base,cur))
                c=best[1] if best[0]<base else cur
            d[j]=z[c]
    return d
res={}
for seed in range(24):
    rng=np.random.default_rng(seed); k=12; sc=np.exp(rng.uniform(-1.3,1.3,k)); W=rng.normal(size=(10,k))/np.sqrt(k)*np.exp(rng.uniform(-.8,.8,k))
    X=dataset(rng,48,k,sc,'same'); Xv=dataset(rng,256,k,sc,'same'); Xs=dataset(rng,256,k,sc,'shift'); Xt=dataset(rng,256,k,sc,'tail')
    for bits in (4,):
        L=2**(bits-1)-1; sa=np.quantile(abs(X),.985)/L; sw=np.quantile(abs(W),.98,axis=1,keepdims=True)/L
        for m,kw in [('emp',{}),('lcb1',dict(kappa=1.0)),('lcb2',dict(kappa=2.0)),('smooth05',dict(sig=0.05)),('smooth10',dict(sig=0.10)),('smooth20',dict(sig=0.2)),('xfit',{})]:
            mode=m.rstrip('0123456789') if not m.startswith('lcb') else 'lcb'
            d=fit(X,W,sa,sw,L,mode,rng=np.random.default_rng(seed+99),**kw)
            for rn,Z in [('fit',X),('iid',Xv),('shift',Xs),('tail',Xt)]:
                Y=Z@W.T; r=loss(Y,W,Z,d,sa,sw,L)/loss(Y,W,Z,np.ones(k),sa,sw,L)
                res.setdefault((m,rn),[]).append(r)
ms=['emp','lcb1','lcb2','smooth05','smooth10','smooth20','xfit']
print('method   '+'  '.join(f'{r:>6}' for r in ['fit','iid','shift','tail']))
for m in ms: print(f'{m:8} '+'  '.join(f'{np.mean(res[(m,r)]):6.3f}' for r in ['fit','iid','shift','tail']))
