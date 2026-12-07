"""Descriptive analysis only: already observed CPU development data, not independent evidence."""
from pathlib import Path
import ast,itertools as it
import pandas as pd
import numpy as np
P=Path(__file__).parent
raw=P.parent/'raw_results'
x=pd.read_csv(raw/'pgre_all_plans.csv')
edge=[]; square=[]; dominance=[]; summ=[]
base=(4,32)
for run,g in x.groupby('run_id'):
    m={ast.literal_eval(r.plan):r for r in g.itertuples()}
    for alt in [(4,16),(8,32)]:
        def row(S):return m[tuple(alt if i in S else base for i in range(6))]
        for k in range(6):
            for S in it.combinations(range(6),k):
                S=set(S); a=row(S)
                for i in sorted(set(range(6))-S):
                    b=row(S|{i});assert b.bytes>a.bytes
                    edge.append(dict(run_id=run,upgrade=str(alt),anchor_size=k,layer=i,anchor=str(sorted(S)),delta_bytes=b.bytes-a.bytes,cal_gain=a.cal_NLL-b.cal_NLL,dev_gain=a.dev_NLL-b.dev_NLL))
                for i,j in it.combinations(sorted(set(range(6))-S),2):
                    b,c,d=row(S|{i}),row(S|{j}),row(S|{i,j})
                    square.append(dict(run_id=run,upgrade=str(alt),anchor_size=k,i=i,j=j,anchor=str(sorted(S)),cal_complementarity=b.cal_NLL+c.cal_NLL-a.cal_NLL-d.cal_NLL,dev_complementarity=b.dev_NLL+c.dev_NLL-a.dev_NLL-d.dev_NLL))
    for a in g[g.global_plan].itertuples():
        feas=g[(~g.global_plan)&(g.bytes<=a.bytes)]
        if feas.empty:continue
        b=feas.sort_values(['cal_NLL','bytes','plan']).iloc[0]
        dom=feas[(feas.dev_NLL<=a.dev_NLL)&((feas.bytes<a.bytes)|(feas.dev_NLL<a.dev_NLL))]
        dominance.append(dict(run_id=run,global_plan=a.plan,global_bytes=a.bytes,global_dev=a.dev_NLL,local_cal_plan=b.plan,local_bytes=b.bytes,local_dev=b.dev_NLL,cal_selected_dominates=bool(b.dev_NLL<=a.dev_NLL and (b.bytes<a.bytes or b.dev_NLL<a.dev_NLL)),oracle_dominators=len(dom),candidate_count=len(feas)))
e=pd.DataFrame(edge); s=pd.DataFrame(square); d=pd.DataFrame(dominance)
for n,t in [('upgrade_edges',e),('interaction_squares',s),('dominance',d)]:t.to_csv(P/(n+'.csv'),index=False)
for keys,g in e.groupby(['run_id','upgrade']):
    q=s[(s.run_id==keys[0])&(s.upgrade==keys[1])]
    summ.append(dict(run_id=keys[0],upgrade=keys[1],n_edges=len(g),dev_harm_gt_1e4=int((g.dev_gain< -1e-4).sum()),cal_harm_gt_1e4=int((g.cal_gain< -1e-4).sum()),sign_disagreement_gt_1e4=int(((g.dev_gain*g.cal_gain<0)&(abs(g.dev_gain)>1e-4)&(abs(g.cal_gain)>1e-4)).sum()),n_squares=len(q),dev_complement_gt_1e4=int((q.dev_complementarity>1e-4).sum()),dev_substitute_gt_1e4=int((q.dev_complementarity< -1e-4).sum())))
a=pd.DataFrame(summ);a.to_csv(P/'structure_summary.csv',index=False)
print(a.to_string(index=False)); print('sum',a.sum(numeric_only=True).to_dict());print('dominance',len(d),int(d.cal_selected_dominates.sum()),int((d.oracle_dominators>0).sum())); print('unit: 6 related trained networks; edges/squares share configs; no inferential p values.')
# Offline replay of greedy on complete pre-measured cube. Not a new model evaluation.
# Compare with exact calibration/dev oracle; these oracles use all plans, NOT equal query cost.
rr=[]
for run,g in x.groupby('run_id'):
    m={ast.literal_eval(r.plan):r for r in g.itertuples()}
    for alt in [(4,16),(8,32)]:
        def row(S):return m[tuple(alt if i in S else base for i in range(6))]
        S=set();seen={tuple()}
        for k in range(1,6):
            cand=[S|{i} for i in range(6) if i not in S];seen.update(tuple(sorted(t)) for t in cand)
            S=min(cand,key=lambda t:(row(t).cal_NLL,tuple(sorted(t))))
            if k not in (2,3,4):continue
            C=list(it.combinations(range(6),k)); a=row(S); b=min((row(t) for t in C),key=lambda r:r.cal_NLL); c=min((row(t) for t in C),key=lambda r:r.dev_NLL)
            rr.append(dict(run_id=run,upgrade=str(alt),k=k,greedy_plan=a.plan,greedy_queries=len(seen),cal_oracle_plan=b.plan,dev_oracle_plan=c.plan,greedy_cal_regret=a.cal_NLL-b.cal_NLL,greedy_dev_regret=a.dev_NLL-c.dev_NLL,cal_oracle_dev_regret=b.dev_NLL-c.dev_NLL,greedy_bytes=a.bytes,oracle_bytes=b.bytes))
r=pd.DataFrame(rr);r.to_csv(P/'greedy_replay.csv',index=False); print('greedy replay',len(r),'nonzero cal regret >1e-4',int((r.greedy_cal_regret>1e-4).sum()),'mean cal regret',r.greedy_cal_regret.mean(),'mean dev regret greedy',r.greedy_dev_regret.mean(),'mean dev regret cal oracle',r.cal_oracle_dev_regret.mean());print('Greedy vs full oracle NOT equal-query, and fixed-cardinality subsets only.')
