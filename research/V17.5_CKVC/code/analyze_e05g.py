import json,sys,collections
for d in sys.argv[1:]:
    r=json.load(open(f'{d}/out/e05_records.json'))
    by=collections.defaultdict(dict)
    for x in r:
        by[x['method']][(x['task'],x['id'])]=x
    ms=sorted(by,key=lambda m:(m!='bf16',m!='rtn',m))
    print(d)
    rt=by['rtn']; mx=by['ckvc_mix']
    def nll(m): v=[x['nll_closed'] for k,x in by[m].items() if k[0]=='wiki']; return sum(v)/len(v)
    gmix=nll('rtn')-nll('ckvc_mix')
    for m in ms:
        ni=[x['correct'] for k,x in by[m].items() if k[0]=='niah']
        ff=[x.get('frozen_frac') for k,x in by[m].items() if x.get('frozen_frac') is not None]
        fz=(sum(f if isinstance(f,(int,float)) else sum(f)/len(f) for f in ff)/len(ff)) if ff else None
        g=nll('rtn')-nll(m)
        print(f'  {m:18s} niah {sum(ni):3d}/{len(ni)}  nll {nll(m):.4f}  gain_vs_rtn {g:+.4f} ({100*g/gmix if gmix else 0:5.0f}% of mix)  frozen {fz}')
