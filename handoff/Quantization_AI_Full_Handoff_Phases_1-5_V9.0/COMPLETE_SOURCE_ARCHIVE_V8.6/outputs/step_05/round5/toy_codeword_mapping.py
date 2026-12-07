import numpy as np, math
N=16; B=4; LEVELS=np.linspace(-1,1,N)
def cost(perm, probs, bit_probs):
    perm=np.asarray(perm); inv=np.empty(N,dtype=int); inv[perm]=np.arange(N)
    codes=perm[:,None] ^ (1<<np.arange(B))[None,:]
    j=inv[codes]; diff=LEVELS[j]-LEVELS[:,None]
    return float(np.sum(probs[:,None]*np.asarray(bit_probs)[None,:]*diff**2))
def anneal(probs, bit_probs, steps=20000, seed=0):
    rng=np.random.default_rng(seed); perm=np.arange(N); cur=cost(perm,probs,bit_probs)
    best=perm.copy(); bestc=cur; T0=max(cur,1e-12)*.05
    for t in range(steps):
        i,j=rng.integers(0,N,2)
        if i==j: continue
        perm[i],perm[j]=perm[j],perm[i]; new=cost(perm,probs,bit_probs)
        T=T0*(1-t/steps)**2+1e-14
        if new<cur or rng.random()<math.exp(min(0,(cur-new)/T)):
            cur=new
            if cur<bestc: bestc=cur; best=perm.copy()
        else: perm[i],perm[j]=perm[j],perm[i]
    return best,bestc
if __name__=='__main__':
    x=LEVELS; uniform=np.ones(N)/N
    center=np.exp(-.5*(x/.35)**2); center/=center.sum()
    skew=np.exp(-np.abs(x)/.4); skew[x>0]*=1.7; skew/=skew.sum()
    scenarios=[('uniform_iid',uniform,[1e-5]*4),('center_heavy_MSB',center,[1e-5,1e-5,2e-5,8e-5]),('skewed_LSB',skew,[8e-5,2e-5,1e-5,1e-5])]
    binary=np.arange(N); gray=np.array([i^(i>>1) for i in range(N)])
    for name,p,bp in scenarios:
        vals=[]
        for seed in range(5): vals.append(anneal(p,bp,20000,seed)[1])
        print(name,'binary',cost(binary,p,bp),'gray',cost(gray,p,bp),'optimized_mean',np.mean(vals),'optimized_best',min(vals))
