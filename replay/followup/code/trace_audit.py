"""Alternate checker. No project scoring, geometry, observation or certification code."""
from decimal import Decimal as D,ROUND_HALF_UP
from collections import defaultdict,Counter
from itertools import combinations
from functools import lru_cache
import csv,random,json,time
import numpy as np
from freeze import ROOT,OUT,save,sha
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as fd:yield from csv.DictReader(fd)
def load():
    df={}
    for x in read(ROOT/'historical_preflight/results/windows-stage18/generated/Stage18_6_FCID_Factor_Variability_Audit.csv'):
        a=float(x['mean'])
        d=float(x['scaled_sd']) if x['scaled_sd'] else a/4
        df[str(int(D(x['code'])))]=(max(0,a-d),a+d)
    masses=defaultdict(Counter)
    later=set()
    for x in read(ROOT/'data/raw/Recipes_WWEIA_FCID_0510.csv'):
        if x['WWEIA_0510_IND']=='1':later.add(x['Food_Code'])
        if x['Mod_Code']=='0' and x['FCID_Code'] and D(x['Commodity_Weight'] or 0)>0:
            masses[x['Food_Code']][str(int(D(x['FCID_Code'])))]+=D(x['Commodity_Weight'])
    return dict(sorted(df.items())),masses,later
def simplex(n,r,lo,hi):
    # Ordered mixtures of prefixes, intersect their edges with each end of the rank band.
    base=np.tril(np.ones((n,n)))/np.arange(1,n+1)[:,None]
    vs=[v for v in base if lo<=v[r]<=hi]
    for u,v in combinations(base,2):
        for wall in {lo,hi}:
            if min(u[r],v[r])<wall<max(u[r],v[r]):
                vs.append(u+(v-u)*((wall-u[r])/(v[r]-u[r])))
    assert vs
    return np.array(vs)
def recipe(m,df,wide):
    keys=sorted(m,key=lambda k:(-m[k],int(k)))
    n=len(keys)
    share=[m[k]/sum(m.values()) for k in keys]
    j=max(range(n),key=lambda i:sum(map(lambda v:D(str(v)),df[keys[i]]))*(D(1)/(i+1)-(D(1)/n if i==0 else 0)))
    rad=D('.05' if wide else '.01')
    center=(share[j]/(2*rad)).quantize(D('1'),rounding=ROUND_HALF_UP)*2*rad
    lo,hi=max(center-rad,D(1)/n if j==0 else D(0)),min(center+rad,D(1)/(j+1))
    assert lo<=share[j]<=hi
    return keys,np.array(list(map(float,share))),j,float(lo),float(hi)
def check_traces(rows):
    df,m,later=load()
    allworlds={}
    for beta in [True,False]:
        group=[]
        for seed in range(941301,941365):
            g=random.Random(seed)
            group.append({k:a+(b-a)*(g.betavariate(2,2) if beta else g.random()) for k,(a,b) in df.items()})
        allworlds[beta]=group
    count=Counter()
    for r in rows:
        assert later.isdisjoint(r['ids'])
        foods=[recipe(m[c],df,r['variant']=='wide') for c in r['ids']]
        keys=sorted(set(foods[0][0]+foods[1][0]))
        lower,upper=np.array([df[k] for k in keys]).T
        def matrix(food,fixed):
            codes,weights,j,l,h=food
            if fixed:l=h=weights[j]
            vs=simplex(len(codes),j,l,h)
            out=np.zeros((len(vs),len(keys)))
            out[:,[keys.index(c) for c in codes]]=vs
            return out
        @lru_cache(None)
        def geometry(a,b):
            x,y=matrix(foods[0],a),matrix(foods[1],b)
            return (x[:,None,:]-y[None,:,:]).reshape(-1,len(keys))
        @lru_cache(None)
        def decision(path):
            count['distinct_checks']+=1
            lo,hi=lower.copy(),upper.copy()
            for k,val in path:
                if k.startswith('factor:'):
                    idx=keys.index(k.split(':')[1])
                    assert lo[idx]<=val<=hi[idx]
                    lo[idx]=hi[idx]=val
            mat=geometry(*(any(k.startswith('share:'+side+':') for k,_ in path) for side in ['A','B']))
            mid=mat@((hi+lo)/2)
            radius=abs(mat)@((hi-lo)/2)
            tol=max(1e-12,max(hi)*np.finfo(float).eps*(8+4*sum(len(f[0]) for f in foods)))
            return 'A_LOWER' if max(mid+radius)<-tol else 'B_LOWER' if min(mid-radius)>tol else 'ABSTAIN'
        assert r['initial']==(decision(())!='ABSTAIN')
        for t,world in zip(r['trials'],allworlds[r['variant']=='beta'],strict=True):
            a,b=(sum(v*world[k] for k,v in zip(f[0],f[1])) for f in foods)
            for name,(d,trace) in t.items():
                count['traces']+=1
                assert len(trace)<=2 and len(set(trace))==len(trace)
                path=()
                for action in trace:
                    assert decision(path)=='ABSTAIN'
                    if action.startswith('share:'):
                        _,side,rank=action.split(':')
                        f=foods[['A','B'].index(side)]
                        assert int(rank)==f[2]+1 and f[3]<f[4]
                        val=f[1][f[2]]
                    else:val=world[action.split(':')[1]]
                    path+=((action,float(val)),)
                assert decision(path)==d,(r['ids'],path,d,decision(path))
                assert d=='ABSTAIN' or (d=='A_LOWER' and a<b) or (d=='B_LOWER' and b<a)
                count['queries']+=len(trace)
                count['certificates']+=int(d!='ABSTAIN')
        decision.cache_clear()
        geometry.cache_clear()
    return dict(count)
if __name__=='__main__':
    t=time.perf_counter()
    file=OUT/'final.jsonl'
    rows=[json.loads(l) for l in file.read_text().splitlines()]
    assert len(rows)==376
    out=check_traces(rows)
    out.update(elapsed=time.perf_counter()-t,sha256=sha(file),mismatches=0)
    print(out)
    save(OUT/'trace-audit.json',out)
