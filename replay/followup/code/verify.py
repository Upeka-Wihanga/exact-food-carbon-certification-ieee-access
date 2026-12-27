import json
from collections import Counter
import numpy as np
from freeze import sha,OUT,save,check
def read(name):return json.loads((OUT/name).read_text())
def verify(summary,rows):
    checks=0
    for name in summary:
        variant=name if name in ('wide','prior','beta') else 'base'
        subset=[r for r in rows if r['variant']==variant and (r['panel']=='large')==(name=='large') and (name!='new_order' or r['new_order'])]
        cats=sorted(set(r['category'] for r in subset))
        rng=np.random.default_rng(941401)
        groups=rng.integers(len(cats),size=(5000,len(cats)))
        worlds=rng.integers(64,size=(5000,64))
        counts=np.array([sum(r['category']==c for r in subset) for c in cats])
        trials=counts[groups].sum(axis=1)*64
        item=summary[name]
        assert len(subset)==item['pairs'] and item['trials']==len(subset)*64
        sums={}
        for method,m in item['methods'].items():
            values=np.zeros((len(cats),64,3),dtype=int)
            for r in subset:
                for w,t in enumerate(r['trials']):
                    d,path=t[method]
                    values[cats.index(r['category']),w]+=[int(d!='ABSTAIN'),len(path),sum(a.startswith('share:') for a in path)]
            assert list(values.sum(axis=(0,1)))==[m['certified'],m['queries'],m['shares']]
            sums[method]=np.vstack([values.sum(axis=(0,1)),np.take_along_axis(values[groups].sum(axis=1),worlds[:,:,None],axis=1).sum(axis=1)])
        for k,res in item['versus'].items():
            dif=Counter((t['stop'][0]!='ABSTAIN',t[k][0]!='ABSTAIN') for r in subset for t in r['trials'])
            assert (dif[True,False],dif[False,True])==(res['gains'],res['losses'])
            raw=sums['stop']
            ref=sums[k]
            effects={'coverage_pp':100*(raw[:,0]-ref[:,0])/np.r_[item['trials'],trials]}
            for label,vec in [('savings_pct',[0,1,0]),('share_double_pct',[0,1,1]),('factor_double_pct',[0,2,-1])]:
                effects[label]=100*((ref-raw)@vec)/(ref@vec)
            for label,series in effects.items():
                np.testing.assert_allclose([series[0],*np.percentile(series[1:],[2.5,97.5])],res[label],atol=1e-10,rtol=0)
                checks+=1
    return checks
if __name__=='__main__':
    check()
    for k,v in read('registration.json').items():assert sha(OUT/k)==v
    assert sha(OUT/'registration.json')==read('amendment.json')['original']
    assert sha(OUT/'amendment.json')==read('amendment2.json')['previous']
    assert sha(OUT/'bounded.py')==read('amendment.json')['driver']
    assert sha(OUT/'run.py')==read('amendment2.json')['driver']
    full=OUT/'final.jsonl'
    prefix=OUT/'main.jsonl'
    if prefix.exists():assert full.read_bytes().startswith(prefix.read_bytes())
    assert sha(full)==sha(OUT/'replay.jsonl')==read('final-run.json')['sha256']==read('replay-run.json')['sha256']
    assert sha(OUT/'final-summary.json')==sha(OUT/'replay-summary.json')
    rows=[json.loads(l) for l in full.read_text().splitlines()]
    pairs=read('cohort.json')['pairs']
    assert len(set(c for p in pairs for c in p['ids']))==254
    assert [(r['ids'],r['variant']) for r in rows]==[(p['ids'],v) for v in ['base','wide','prior','beta'] for p in pairs if v=='base' or p['panel']=='small']
    n=verify(read('final-summary.json'),rows)
    rec={'traces_identical':True,'summaries_identical':True,'recalculated_point_and_ci_sets':n,'rows':len(rows),'main_sha256':sha(full),'prefix_checks':len(prefix.read_text().splitlines()) if prefix.exists() else None}
    print(rec)
    save(OUT/'verification.json',rec)
