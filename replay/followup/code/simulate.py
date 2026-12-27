"""Portable execution from regenerated provider inputs. Runs only inside a new work directory."""
import sys, json, time
from concurrent.futures import ProcessPoolExecutor
import run as amended
from study import worker
from cohort import cohort
from freeze import OUT,save,sha
from analyze import analyze
from trace_audit import check_traces,load
from grid_audit import checker
from verify import verify
def main():
    assert __debug__, 'Do not disable Python assertions'
    started=time.perf_counter()
    reference=json.loads((OUT/'expected.json').read_text())
    design,mass=cohort()
    # The legacy local inventory screened out zero additional historical IDs.
    # This replay omits its paths and compares the actual selected roster by digest.
    import hashlib
    assert hashlib.sha256(json.dumps(design['pairs'],sort_keys=True).encode()).hexdigest()==reference['roster']
    assert design['counts']==reference['counts'] and design['unpaired']==44 and design['historical_only']==1238
    tasks=[(p,[mass[c] for c in p['ids']],v) for v in ['base','wide','prior','beta'] for p in design['pairs'] if v=='base' or p['panel']=='small']
    assert len(tasks)==376
    dest=OUT/'computed.jsonl'
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool,dest.open('x',encoding='utf8') as out:
        for j,r in enumerate(pool.map(worker,tasks),1):
            out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            if j%40==0 or j==376:print('Completed',j,'of',len(tasks),flush=True)
    rows=[json.loads(s) for s in dest.read_text().splitlines()]
    summary=analyze(rows)
    save(OUT/'computed-summary.json',summary)
    checks=verify(summary,rows)
    traces=check_traces(rows)
    df,m,_=load()
    for mode,name in [(False,'grid-audit'),(True,'grid-chord')]:
        results=[x for r in rows if r['variant']=='base' for x in checker(r,df,m,mode)]
        save(OUT/(name+'.json'),results)
        assert len(results)==40 and sum(x['separated'] for x in results)==(40 if mode else 34)
    checksums={n:sha(OUT/f) for n,f in [('traces','computed.jsonl'),('summary','computed-summary.json'),('strip','grid-audit.json'),('chord','grid-chord.json')]}
    receipt={'matched':{k:v==reference[k] for k,v in checksums.items()},'hashes':checksums,'audit':traces,'intervals':checks,'seconds':time.perf_counter()-started}
    print(receipt,flush=True)
    save(OUT/'receipt.json',receipt)
    assert all(receipt['matched'].values()) and traces==reference['audit'] and checks==144
if __name__=='__main__':main()
