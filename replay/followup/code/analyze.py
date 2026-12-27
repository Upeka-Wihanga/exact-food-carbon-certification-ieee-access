import json,sys
from collections import Counter
import numpy as np
from freeze import OUT,save,sha
from study import METHODS
def metrics(rows):
    cats=sorted(set(r['category'] for r in rows))
    x=np.array([[[[int(d!='ABSTAIN'),len(a),sum(k.startswith('factor:') for k in a)]
               for d,a in [trial[name] for name in METHODS]] for trial in r['trials']] for r in rows])
    assert x.shape==(len(rows),64,len(METHODS),3)
    group=np.array([cats.index(r['category']) for r in rows])
    rng=np.random.default_rng(941401)
    def weights(n):
        idx=rng.integers(n,size=(5000,n))
        return np.array([np.bincount(v,minlength=n) for v in idx],dtype=float)
    g,w=weights(len(cats)),weights(64)
    # Sum over shared worlds and resampled categories with their actual cluster sizes.
    totals=x.sum(axis=(0,1))
    sims=np.einsum('bp,pwmf,bw->bmf',g[:,group],x,w,optimize=True)
    den=(g[:,group].sum(axis=1)*64)
    out=dict(pairs=len(rows),categories=len(cats),worlds=64,trials=len(rows)*64,methods={},versus={})
    for i,name in enumerate(METHODS):
        c,q,f=map(int,totals[i])
        out['methods'][name]=dict(certified=c,coverage_pct=c*100/out['trials'],queries=q,factors=f,shares=q-f,mean_queries=q/out['trials'])
        if i==0:continue
        delta=x[:,:,0,0]-x[:,:,i,0]
        def est(pt,boot):
            return [float(pt),*np.quantile(boot,[.025,.975]).tolist()]
        effect=dict(gains=int((delta>0).sum()),losses=int((delta<0).sum()),
             coverage_pp=est(100*delta.mean(),100*(sims[:,0,0]-sims[:,i,0])/den))
        for label,a,b in [('savings_pct',1,0),('factor_double_pct',1,1),('share_double_pct',2,-1)]:
            cost=totals[:,1]*a+totals[:,2]*b
            res=sims[:,:,1]*a+sims[:,:,2]*b
            assert np.all(res[:,i]>0)
            effect[label]=est(100*(1-cost[0]/cost[i]),100*(1-res[:,0]/res[:,i]))
        effect['joint_numeric_rule']=bool(effect['coverage_pp'][1]>-.5 and effect['savings_pct'][1]>0)
        effect['coverage_degenerate']=bool(np.all(delta==0))
        out['versus'][name]=effect
    return out

def grid(rows,n):
    records=[]
    for r in rows:
        a=r['scores']['exact']
        if not a:continue
        b=r['scores'][str(n)]
        def ties(x):return [i for i,y in enumerate(x) if max(x)-y<=1e-12]
        p,q=ties(a),ties(b)
        loss=max(a)-a[q[0]]
        records.append(dict(pair=r['ids'],changed=p[0]!=q[0],exact_tie=len(p)>1,grid_tie=len(q)>1,
                            loss_pp=100*loss,material=loss>1e-8,tied_choice=q[0] in p))
    return dict(unresolved=len(records),changed=sum(t['changed'] for t in records),
                changed_tied=sum(t['changed'] and t['tied_choice'] for t in records),
                changed_subthreshold=sum(t['changed'] and not (t['material'] or t['tied_choice']) for t in records),
                tied_exact=sum(t['exact_tie'] for t in records),tied_grid=sum(t['grid_tie'] for t in records),
                material=sum(t['material'] for t in records),mean_loss_pp=float(np.mean([r['loss_pp'] for r in records])),
                max_loss_pp=max(r['loss_pp'] for r in records),changes=[r for r in records if r['changed']])

def analyze(data):
    out={}
    for name in ['small','large','new_order','wide','prior','beta']:
        panel='large' if name=='large' else 'small'
        v=name if name in ['wide','prior','beta'] else 'base'
        rows=[r for r in data if r['panel']==panel and r['variant']==v and (name!='new_order' or r['new_order'])]
        out[name]=metrics(rows)
        if name in ['small','large']:out[name]['grid']={str(n):grid(rows,n) for n in [9,17]}
    return out
if __name__=='__main__':
    tag=sys.argv[1]
    f=OUT/(tag+'.jsonl')
    assert sha(f)==json.loads((OUT/(tag+'-run.json')).read_text())['sha256']
    data=[json.loads(l) for l in f.read_text().splitlines()]
    assert len(data)==376
    summary=analyze(data)
    save(OUT/(tag+'-summary.json'),summary)
    for name,r in summary.items():
        print(name,r['methods']['stop'])
        for k,v in r['versus'].items():
            print(k,'coverage',np.round(v['coverage_pp'],3),'savings',np.round(v['savings_pct'],2),v['gains'],v['losses'])
        for k,v in r.get('grid',{}).items():print(k,{a:b for a,b in v.items() if a!='changes'})
