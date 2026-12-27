import json,math,random,time,sys,platform,os
from decimal import Decimal
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from cohort import cohort,read,archive
from freeze import check,OUT,save,sha
from food_carbon_cert.stage26 import (ActionKind, B4OneStepVoi, PolicyComputationCache,
    Stage26FoodState,Stage26PairState,StartingShareRegime,make_starting_share_disclosure,
    apply_observation,available_actions,certify_stage26_state,select_share_rank,state_value)
from food_carbon_cert.uncertainty import FactorInterval
from matched_scoring_benchmark import ordered_actions,share_law
from two_query_reference import Reference
from adaptivity_bound import Continuations
from fcid_coverage_confirmation import conditional_value,normalized_observation
from benchmark_screened_policy import observations,first_best
from run_frozen_evaluation import false_direction,observation_contained
EPS=1e-12
METHODS=['stop','full','B4','B4last','B4stop','hybrid','grid9']
GRID={n:(np.arange(n)+.5)/n for n in [9,17]}
@lru_cache(None)
def factors():
    table={}
    for r in read(archive/'generated/Stage18_6_FCID_Factor_Variability_Audit.csv'):
        mean=float(r['mean'])
        sd=float(r['scaled_sd'] or 'nan')
        if not math.isfinite(sd):sd=mean*.25
        table[str(int(Decimal(r['code'])))]=FactorInterval(max(0.,mean-sd),mean+sd)
    return table
@lru_cache(None)
def worlds(beta):
    out=[]
    for seed in range(941301,941365):
        g=random.Random(seed)
        out.append({k:i.lower+(i.upper-i.lower)*(g.betavariate(2,2) if beta else g.random()) for k,i in sorted(factors().items())})
    return out
def make(pair,masses,reg):
    foods=[]
    weights=[]
    for c,m in zip(pair['ids'],masses,strict=True):
        keys=tuple(sorted(m,key=lambda k:(-m[k],int(k))))
        rank=select_share_rank(keys,factors()).rank
        shares=[m[k]/sum(m.values()) for k in keys]
        slab=make_starting_share_disclosure(ingredient_count=len(keys),rank=rank,latent_share=shares[rank-1],regime=reg)
        foods.append(Stage26FoodState(c,keys,rank,slab.interval))
        weights.append([float(x) for x in shares])
    ff={k:factors()[k] for food in foods for k in food.factor_keys}
    return Stage26PairState(*foods,ff,frozenset(),2),weights

def evaluate(start,weights,reg,variant,count=64):
    cache=PolicyComputationCache()
    b4=B4OneStepVoi(cache)
    initial=state_value(start,cache).certified
    actions=() if initial else ordered_actions(start)
    ref=Reference(start,actions,share_law(start,.75 if variant=='prior' else .5))
    options=[Continuations(ref,a) for a in actions]
    first={'exact':[float(o.exact()) for o in options]}
    for n in ([9,17] if variant=='base' else [9]):
        first[str(n)]=[float(o.grid(GRID[n])) for o in options]
    for v in first.values():
        assert all(-1e-9<=x<=1+1e-9 for x in v)
    def choose(state,method,previous,x):
        if method.startswith('B4') or (method=='hybrid' and previous is None):
            d=b4.choose_action(state,reg)
            if d is None:return None
            if (method=='B4stop' or (method=='B4last' and previous is not None)) and max(s.expected_certification for s in d.scores)<=EPS:return None
            return d.action
        if previous is None:
            legal=actions
            scores=first['9' if method=='grid9' else 'exact']
        else:
            legal=ordered_actions(state)
            z=normalized_observation(start,previous,x)
            if method=='grid9':
                o=options[actions.index(previous)]
                if previous.kind==ActionKind.FACTOR:vals=o.probabilities(o.rows[0],(z,),GRID[9])
                else:vals=o.probabilities(o.events(z),(),GRID[9])
                scores=[vals[o.actions.index(a)] for a in legal]
            else:scores=[conditional_value(ref,previous,z,a) for a in legal]
        if not legal or (method!='full' and max(scores)<=EPS):return None
        return legal[first_best(scores)]
    outcomes=[]
    for obs,truth in observations(start,*weights,worlds(variant=='beta')[:count]):
        paths={}
        terminals={}
        for method in METHODS:
            state=start
            path=[]
            previous=x=None
            while state.remaining_budget and not state_value(state,cache).certified:
                a=choose(state,method,previous,x)
                if a is None:break
                assert a in available_actions(state,cache) and a.action_id not in path
                x=obs.reveal(a)
                assert observation_contained(state,a,x)
                state=apply_observation(state,a.acquisition,x)
                path.append(a.action_id)
                previous=a
            key=tuple(path)
            assert len(path)==state.spent<=2
            if key not in terminals:
                result=certify_stage26_state(state)
                assert not false_direction(result.decision,truth)
                assert state_value(state,cache).certified==(result.decision.value!='ABSTAIN')
                terminals[key]=result.decision.value
            paths[method]=[terminals[key],path]
        for stopped,full in [('stop','full'),('B4stop','B4'),('B4last','B4')]:
            assert paths[stopped][1]==paths[full][1][:len(paths[stopped][1])]
        outcomes.append(paths)
    return dict(initial=initial,actions=[a.action_id for a in actions],scores=first,trials=outcomes)
def worker(task):
    pair,masses,v=task
    reg=StartingShareRegime.PLUS_MINUS_5PP if v=='wide' else StartingShareRegime.PLUS_MINUS_1PP
    start,weights=make(pair,masses,reg)
    return dict(**pair,variant=v,**evaluate(start,weights,reg,v))
def inputs():
    design,mass=cohort()
    assert design==json.loads((OUT/'cohort.json').read_text())
    for v in ['base','wide','prior','beta']:
        for pair in design['pairs']:
            if v=='base' or pair['panel']=='small':
                yield pair,[mass[c] for c in pair['ids']],v
def rehearsal():
    from matched_scoring_benchmark import fcid_states,REGIME
    from fcid_coverage_confirmation import recipe_shares
    from benchmark_exact_stopping import run_exact_stop
    cases,_=fcid_states(8)
    shares=recipe_shares(cases)
    t=time.perf_counter()
    n=0
    for _,_,s in cases:
        weights=[shares[f.recipe_id] for f in (s.food_a,s.food_b)]
        v=evaluate(s,weights,REGIME,'base',8)
        expected,_=run_exact_stop(s,list(observations(s,*weights,worlds(False)[:8])))
        assert [(int(r['stop'][0]!='ABSTAIN'),len(r['stop'][1])) for r in v['trials']]==expected
        n+=int(not v['initial'])
    print('Old pairs, 8 worlds each, matched legacy implementation',len(cases),'unresolved',n,'elapsed',time.perf_counter()-t)
def execute(tag,workers):
    check()
    tasks=list(inputs())
    seal={f:sha(OUT/f) for f in ['study.py','freeze.py','cohort.py','cohort.json','Protocol.md','baseline.json','analyze.py']}
    registration=OUT/'registration.json'
    if not registration.exists():save(registration,seal)
    assert seal==json.loads(registration.read_text())
    print('registered',sha(registration),len(tasks),flush=True)
    t=time.perf_counter()
    file=OUT/(tag+'.jsonl')
    with file.open('x',encoding='utf8') as f,ProcessPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(worker,tasks),1):
            f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
            if i%20==0 or i==len(tasks):
                f.flush()
                print(tag,i,len(tasks),round(time.perf_counter()-t,2),flush=True)
    save(OUT/(tag+'-run.json'),dict(seconds=time.perf_counter()-t,workers=workers,platform=platform.platform(),python=sys.version,numpy=np.__version__,sha256=sha(file),registration=sha(registration)))
if __name__=='__main__':
    if sys.argv[1]=='pilot':rehearsal()
    else:execute(sys.argv[1],int(sys.argv[2]))
