"""Descriptive reanalysis of previously measured CPU development results. No new model runs."""
from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import kendalltau, spearmanr
p=Path(__file__).resolve().parent; raw=p.parent/'raw_results'
d=pd.read_csv(raw/'cnrg_all_triples.csv'); out=[]
for run,g in d.groupby('run_id'):
    for col in ['vector_additive','vector_pair','loss_pair','cal_actual']:
        k=3; top=g.nsmallest(k,col); opt=g.cal_actual.min(); devopt=g.dev_actual.min()
        out.append(dict(run_id=run,proxy=col,rmse_cal=np.sqrt(np.mean((g[col]-g.cal_actual)**2)),kendall_cal=kendalltau(g[col],g.cal_actual).statistic,top3_cal_recall=len(set(top.plan)&set(g.nsmallest(k,'cal_actual').plan))/k,cal_regret=top.iloc[0].cal_actual-opt,dev_regret=top.iloc[0].dev_actual-devopt,top3_dev_oracle_regret=top.dev_actual.min()-devopt,cal_dev_spearman=spearmanr(g.cal_actual,g.dev_actual).statistic))
a=pd.DataFrame(out); a.to_csv(p/'cnrg_reanalysis.csv',index=False)
d=pd.read_csv(raw/'pgre_all_plans.csv'); out=[]
for run,g in d.groupby('run_id'):
    # Global versus local at EXACT same payload, conditional on enumerated plans only.
    gg=g[g.global_plan]; ll=g[~g.global_plan]
    for b in sorted(set(gg.bytes)&set(ll.bytes)):
        a1=gg[gg.bytes==b].sort_values('cal_NLL').iloc[0]; a2=ll[ll.bytes==b].sort_values('cal_NLL').iloc[0]
        out.append(dict(run_id=run,bytes=b,global_plan=a1.plan,local_plan=a2.plan,global_dev=a1.dev_NLL,local_dev=a2.dev_NLL,local_minus_global=a2.dev_NLL-a1.dev_NLL))
b=pd.DataFrame(out,columns=['run_id','bytes','global_plan','local_plan','global_dev','local_dev','local_minus_global']); b.to_csv(p/'pgre_exact_byte_reanalysis.csv',index=False)
d=pd.read_csv(raw/'sea_candidates.csv'); out=[]
for run,g in d.groupby('run_id'):
    for col in ['signed','unsigned','KL','flip']:
        out.append(dict(run_id=run,proxy=col,spearman_with_dev_success=spearmanr(g[col],g.dev_success).statistic,unique_score_count=g[col].nunique(),dev_success_range=g.dev_success.max()-g.dev_success.min()))
c=pd.DataFrame(out); c.to_csv(p/'sea_proxy_reanalysis.csv',index=False)
print('CNRG means:'); print(a.groupby('proxy').mean(numeric_only=True).to_string()); print('PGRE exact intersection',len(b)); print(b.to_string(index=False)); print('SEA proxy correlations:'); print(c.to_string(index=False))
