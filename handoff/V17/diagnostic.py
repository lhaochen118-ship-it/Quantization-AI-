import numpy as np, csv, itertools
from pathlib import Path
P=Path(__file__).parent
# exact allocation: upgrade 4 of 12 equal-cost rows; gains known and positive
N=12; K=4; plans=np.array(list(itertools.combinations(range(N),K)))
mask=np.zeros((len(plans),N)); mask[np.arange(len(plans))[:,None],plans]=1
betas=[0,.25,.5,.75,1]
def sample(rng,n,p):
    rare=rng.random(n)<p
    directions=np.where(rare[:,None],np.r_[np.ones(4)*.025,np.ones(4)*.19,np.ones(4)*.035],np.r_[np.ones(4)*.19,np.ones(4)*.025,np.ones(4)*.035])
    directions=directions*rng.lognormal(0,.25,(n,N)); directions/=directions.sum(1,keepdims=True)
    energy=rng.lognormal(0,.4,n)*np.where(rare,25,1)
    return directions*energy[:,None]
def best(f):return np.argmax(mask@f)
def loss(f):return f.sum()-mask@f
rows=[]
for seed in range(100):
    rng=np.random.default_rng(seed); X=sample(rng,128,.12); A=X.sum(1)
    candidates=[best((X/A[:,None]**b).mean(0)) for b in betas]
    # fixed equal mix of energy-weighted and sequence-normalized risk; both dimensionless
    M=X.mean(0); S=(X/A[:,None]).mean(0); L=np.stack([loss(M)/M.sum(),loss(S)/S.sum()]); robust=int(np.argmin((L-L.min(1,keepdims=True)).max(0)))
    for p in [.0,.005,.12,.35]:
        # independent samples for selection and evaluation; not same as calibration
        V=sample(rng,256,p); T=sample(rng,8192,p); f=T.mean(0); l=loss(f)/f.sum(); v=loss(V.mean(0)); chosen=candidates[int(np.argmin(v[candidates]))]
        for m,i in list(zip([f'beta{b}' for b in betas],candidates))+[('minimax_regret',robust),('independent_dev',chosen)]:
            rows.append([seed,p,m,l[i]-l.min(),l[i],i])
with open(P/'synthetic_results.csv','w') as f:
    w=csv.writer(f);w.writerow(['seed','target_rare_probability','method','normalized_regret','normalized_loss','plan_id']);w.writerows(rows)
for p in [.0,.005,.12,.35]:
    print(p,[(m,round(np.mean([r[3] for r in rows if r[1]==p and r[2]==m]),4)) for m in ['beta0','beta0.25','beta0.5','beta0.75','beta1','minimax_regret','independent_dev']])
