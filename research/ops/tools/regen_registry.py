import json,csv,datetime,sys
st=json.load(open('research/ops/state_anon.json'));J=st.get('jobs',st)
def ts(x): return datetime.datetime.utcfromtimestamp(x).strftime('%m-%d %H:%M') if x else ''
for tr,d,pf in [('V17.5','research/V17.5_CKVC','research/V17.5_CKVC/code/plan_v175.json'),('V17.6','research/V17.6_CellGuard','research/V17.6_CellGuard/code/plan_v176.json')]:
    P=json.load(open(pf)); P=P if isinstance(P,list) else P.get('jobs',P); P={p['id']:p for p in P}
    ids=sorted(set([k for k,v in J.items() if v.get('track')==tr])|set(P))
    old={r['job_id']:r for r in csv.DictReader(open(d+'/EXPERIMENT_REGISTRY.csv'))}
    with open(d+'/EXPERIMENT_REGISTRY.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['job_id','package','model','seed','kind','accel','status','account','pushed_utc','started_utc','finished_utc','tries','note'])
        for i in ids:
            p=P.get(i,{});c=p.get('cfg',{});s=J.get(i,{})
            pk=c.get('package') or old.get(i,{}).get('package','')
            w.writerow([i,pk,c.get('model',old.get(i,{}).get('model','')),c.get('seed',''),p.get('kind',s.get('kind','')),p.get('accel',''),s.get('status','NOT_RUN'),s.get('owner',''),ts(s.get('pushed_at')),ts(s.get('started_at')),ts(s.get('finished_at')),s.get('tries',''),s.get('note','')])
    old2=list(csv.DictReader(open(d+'/GPU_RESOURCE_LEDGER.csv')))
    tot=0
    with open(d+'/GPU_RESOURCE_LEDGER.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['job_id','account_alias','kind','accelerator','started_utc','finished_utc','status','wall_h','note'])
        for i in ids:
            s=J.get(i);p=P.get(i,{})
            if not s: continue
            h=round((s['finished_at']-s['started_at'])/3600,2) if s.get('finished_at') and s.get('started_at') else ''
            if h!='' and s.get('kind')!='cpu': tot+=h
            w.writerow([i,s.get('owner',''),s.get('kind',''),p.get('accel',''),ts(s.get('started_at')),ts(s.get('finished_at')),s.get('status'),h,s.get('note','')])
        w.writerow(['TOTAL_GPU_WALL_H','','','','','','',round(tot,1),'sum of wall time of GPU jobs (1 GPU each; RTX jobs may use 1 of 2 GPUs)'])
    print(tr,len(ids),'gpu_h',round(tot,1))
