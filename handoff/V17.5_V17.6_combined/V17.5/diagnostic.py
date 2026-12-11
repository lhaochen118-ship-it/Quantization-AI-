import numpy as np, csv, pathlib
P=pathlib.Path(__file__).parent

def softmax(x):
    x=x-x.max(1,keepdims=True); x=np.exp(x); return x/x.sum(1,keepdims=True)
def quant(x,b,axis):
    low=x.min(axis,keepdims=True); step=np.maximum((x.max(axis,keepdims=True)-low)/(2**b-1),1e-8)
    z=np.clip(np.rint((x-low)/step),0,2**b-1).astype(int)
    return z, low, step

def optimize(A,target,z,lo,step,b,lam=.01,passes=5):
    # Coordinate search on fixed, legal V grid; each code can move +/-1 from RTN at most.
    orig=z.copy(); z=z.copy(); y=lo+step*z; y0=y.copy(); r=A@y-target
    norm=(A*A).sum(0); scale=np.mean(norm)*lam
    for _ in range(passes):
        for i in range(len(z)):
            a=A[:,i]; s=step[i,0]; grad=a@r; base=y[i]-y0[i]
            best=np.zeros(z.shape[1]); gain=np.zeros(z.shape[1])
            for sign in (-1,1):
                delta=s*sign; valid=(z[i]+sign>=0)&(z[i]+sign<2**b)&(np.abs(z[i]+sign-orig[i])<=1)
                diff=2*delta*grad+norm[i]*delta**2+scale*(2*base*delta+delta**2)
                choose=valid&(diff<gain); gain[choose]=diff[choose];best[choose]=sign
            z[i]+=best.astype(int);r+=a[:,None]*(s*best)[None,:];y[i]+=s*best
    assert np.all(z>=0) and np.all(z<2**b)
    return lo+step*z

def run():
    rows=[]
    for seed in range(40):
        rng=np.random.default_rng(seed); n,d,dv=48,16,12
        K=rng.normal(size=(n,d)); V=.6*K@rng.normal(size=(d,dv))/np.sqrt(d)+.8*rng.normal(size=(n,dv))
        # Prefix/proxy query law uses two anisotropic subspaces. Future test arrays independent.
        scale=np.r_[np.ones(d//2)*1.4,np.ones(d//2)*.35]
        qfit=rng.normal(size=(96,d))*scale
        qsame=rng.normal(size=(192,d))*scale
        qshift=rng.normal(size=(192,d))*scale[::-1]
        qsharp=K[rng.integers(n,size=192)]*4+rng.normal(size=(192,d))*.15
        for bk,bv in [(2,2),(2,3),(3,3)]:
            zk,lk,sk=quant(K,bk,0); Kh=lk+sk*zk
            z,lo,st=quant(V,bv,1); Vr=lo+st*z
            def att(q,k):return softmax(q@k.T/np.sqrt(d))
            A,Ah=att(qfit,K),att(qfit,Kh); Y=A@V
            # same solver, same grid and iterations; difference only target
            own=optimize(Ah,Ah@V,z,lo,st,bv)
            joint=optimize(Ah,Y,z,lo,st,bv)
            # shuffled K error target is negative control
            shuffled=optimize(Ah,Ah@V+(Y-Ah@V)[rng.permutation(len(Y))],z,lo,st,bv)
            lam=.01*np.trace(Ah.T@Ah)/n
            uncon=V+np.linalg.solve(Ah.T@Ah+lam*np.eye(n),Ah.T@(Y-Ah@V))
            R=Y-Ah@V; proj=Ah@np.linalg.lstsq(Ah,R,rcond=1e-10)[0]
            rho=1-(np.sum((R-proj)**2)/max(np.sum(R**2),1e-30))
            for name,q in [('fit',qfit),('same',qsame),('shift',qshift),('sharp',qsharp)]:
                a,h=att(q,K),att(q,Kh); y=a@V; base=np.mean((h@Vr-y)**2)
                for method,v in [('RTN',Vr),('V-only',own),('joint',joint),('shuffled',shuffled),('continuous',uncon)]:
                    mse=np.mean((h@v-y)**2)
                    rows.append(dict(seed=seed,bk=bk,bv=bv,query=name,method=method,mse=mse,ratio=mse/base,projection_rho_fit=rho))
    with open(P/'synthetic_results.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for bv in [(2,2),(2,3),(3,3)]:
        for q in ['fit','same','shift','sharp']:
            print(bv,q, {m:round(np.mean([r['ratio'] for r in rows if (r['bk'],r['bv'])==bv and r['query']==q and r['method']==m]),4) for m in ['V-only','joint','shuffled','continuous']})
    print('rows',len(rows),'mean fit rho',np.mean([r['projection_rho_fit'] for r in rows]))
if __name__=='__main__':run()
