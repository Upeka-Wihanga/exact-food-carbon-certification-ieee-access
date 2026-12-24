"""Retrospective prefix audit. Run against the output directory of the portable replay."""
import sys, json, argparse, os, multiprocessing as mp, hashlib
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
root=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(root/'scripts/stage26'),str(root/'src')]
import run_frozen_evaluation as g
import fcid_coverage_confirmation as f
if (root/'compact-inputs').is_dir():
    import matched_scoring_benchmark as matched
    import audit_fcid_two_query as audit
    f.INPUTS=matched.INPUTS=audit.INPUTS=(audit.INPUTS[0],root/'compact-inputs/fcid-pair-index.csv',root/'compact-inputs/factors.csv')
EPS=1e-12

def row(y,scores):
    # At each query the state was uncertified. Truncation at the first low
    # maximum therefore makes the terminal indicator zero without a new reveal.
    i=next((j for j,m in enumerate(scores) if m<=EPS),len(scores))
    return [int(y),len(scores),sum(m<=EPS for m in scores),int(i<len(scores)),
            int(y and i==len(scores)),i,int(i==0 and len(scores)>0),
            sum(m==0 for m in scores)]

def guan(pair):
    a,b=g._RECIPES[pair.recipe_a_id],g._RECIPES[pair.recipe_b_id]
    result=[]
    for regime in g.REGIMES:
        start,ra,rb,keys=g.build_initial_state(a,b,g._M2,regime)
        ps=[g.OasaTwoStep(g.PolicyComputationCache(training_shares=g._TRAINING[pair.cuisine])),
            g.B4OneStepVoi(g.PolicyComputationCache())]
        class Trace:
            def __init__(self,p):
                self.p,self.cache,self.policy_id=p,p.cache,p.policy_id
                self.s=[]
            def choose_action(self,state,r):
                d=self.p.choose_action(state,r)
                if d is not None:
                    self.s.append(max(a.expected_certification for a in d.scores))
                return d
        for seed in g.SEEDS:
            world=g._WORLDS[seed]
            obs=g.LatentObservations(float(a.ingredients[ra-1].share),float(b.ingredients[rb-1].share),
                                     {k:world[k] for k in keys})
            both=[]
            for pol in ps:
                t=Trace(pol)
                rec=g.execute_policy(t,start,obs,pair,a,b,regime,seed,g.latent_difference(a,b,world))
                assert len(t.s)==rec['stopping_step']
                assert not any(rec[k] for k in ('false_direction','containment_failures','budget_violation','post_certificate_action','repeated_action'))
                both.append(row(rec['terminal_certified'],t.s))
            result.append(both)
    return result

def fcid(task):
    start,sa,sb,worlds=task
    cache=f.PolicyComputationCache()
    actions=f.ordered_actions(start)
    if f.state_value(start,cache).certified:
        return [[row(1,[]),row(1,[])] for _ in worlds]
    if not actions:
        return [[row(0,[]),row(0,[])] for _ in worlds]
    ref=f.Reference(start,actions,f.share_law(start,.5))
    ranked=[dict(action=a,value=ref.score(a,grid_size=5,cell_size=24)['reference']) for a in actions]
    best=f.first_ties(ranked,'value')[0]['action']
    b4=f.POLICIES[f.BASELINE_IDS.index('B4')](cache)
    out=[]
    for world in worlds:
        obs=f.LatentObservations(sa[start.food_a.selected_rank-1],sb[start.food_b.selected_rank-1],world)
        truth=sum(x*world[k] for x,k in zip(sa,start.food_a.factor_keys,strict=True))-sum(x*world[k] for x,k in zip(sb,start.food_b.factor_keys,strict=True))
        def exact(state,first,z):
            if first is None:
                scores.append(max(r['value'] for r in ranked))
                return best
            choices=f.ordered_actions(state)
            if not choices:return None
            c=f.normalized_observation(start,first,z)
            r=[dict(action=a,value=f.conditional_value(ref,first,c,a)) for a in choices]
            scores.append(max(x['value'] for x in r))
            return f.first_ties(r,'value')[0]['action']
        def baseline(state,first,z):
            d=b4.choose_action(state,f.REGIME)
            if d is None:return None
            scores.append(max(x.expected_certification for x in d.scores))
            return d.action
        both=[]
        for fn in [exact,baseline]:
            scores=[]
            both.append(row(f.execute(start,obs,truth,cache,fn),scores))
        out.append(both)
        for tab in [cache.state_values,cache.available_action_sets,cache.immediate_scores,cache.decisions]:tab.clear()
    return out

def report(rows,expected,groups,names):
    x=np.array(rows,dtype=int)
    np.testing.assert_array_equal(x[:,:,:,0],expected)
    def mean(arr):
        if names[0]=='exact':return arr.mean()
        return np.mean([arr[np.asarray(groups)==c].mean() for c in sorted(set(groups))])
    report={'paired_trials':len(rows)*x.shape[1],'outcome_mismatches':0,
            'trace_sha256':hashlib.sha256(x.astype('uint8').tobytes()).hexdigest()}
    for j,name in enumerate(names):
        q=x[:,:,j,:]
        a=dict(zip('certificates queries low_max_actions affected_trials retained_certificates retained_queries first_low_trials zero_max_actions'.split(),map(int,q.sum(axis=(0,1))),strict=True))
        a.update(original_pct=float(100*mean(q[:,:,0])),prefix_pct=float(100*mean(q[:,:,4])))
        report[name]=a
    return report

def run(args):
    ctx=mp.get_context('spawn')
    if args.dataset=='guan':
        src=g.load_source_manifest(root/'data/manifests/source_files.json').by_category('guan_external_recipe_workbook')
        source=g.load_guan(root/'data/raw'/src.expected_filename,expected=src)
        factors=g.normalize_guan_factor_table(source)
        cohort=g.reconstruct_guan_cohort(source,factors=factors)
        pairs=g.build_within_cuisine_pairs(cohort.eligible_recipes)
        g.verify_identities(cohort,pairs,json.loads(g.FROZEN_MANIFEST.read_text()))
        recipes={r.recipe_id:r for r in cohort.eligible_recipes}
        m=g.build_m2_factor_model(cohort.eligible_recipes,factors)
        data=(recipes,m,g.generate_frozen_factor_worlds(m.intervals),g.SEEDS,g.fold_share_priors(recipes,m.intervals))
        path=root/'historical-replay/stage26/primary_arrays.npz'
        if not path.exists():path=root/'results/current/stage26/primary_arrays.npz'
        z=np.load(path)
        expected=np.stack([z['oasa'],z['baseline'][4]],axis=-1).reshape(222,400,2)
        workers=ctx.Pool(args.jobs,initializer=g.initialize_worker,initargs=data)
        tasks=pairs
        fn,groups,names=guan,[p.cuisine for p in pairs],['OASA','B4']
    else:
        base=root/'results/current/coverage-followup/fcid-confirmation'
        design=json.loads((base/'design.json').read_text())
        states={tuple(f.pair_ids([case])[0]):case for case in f.fcid_states(240)[0]}
        cases=[states[tuple(ids)] for ids in design['heldout_ids']]
        shares=f.recipe_shares(cases)
        intervals={k:b for _,_,s in cases for k,b in s.factor_intervals.items()}
        worlds=[f.generate_factor_world(intervals,i) for i in design['factor_seeds']]
        tasks=[(s,shares[s.food_a.recipe_id],shares[s.food_b.recipe_id],[{k:w[k] for k in s.factor_intervals} for w in worlds]) for _,_,s in cases]
        ref=json.loads((base/'holdout_outcomes.json').read_text())
        expected=np.stack([[r[k] for r in ref] for k in ['exact_two_query','B4']],axis=-1)
        workers=ctx.Pool(args.jobs)
        fn,groups,names=fcid,design['categories'][48:],['exact','B4']
    rows=[]
    with workers:
        for i,x in enumerate(workers.imap(fn,tasks),1):
            rows.append(x)
            np.testing.assert_array_equal(np.array(x)[:,:,0],expected[i-1])
            if i%10==0:print(i,len(tasks),round(perf_counter()-timer,1),flush=True)
    result=report(rows,expected,groups,names)
    print(json.dumps(result,indent=2))
    if args.verify:assert json.loads(args.verify.read_text())==result
    if args.output:args.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    timer=perf_counter()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('extraction')
    parser.add_argument('dataset',choices=['guan','fcid'])
    parser.add_argument('--jobs',type=int,default=6)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--verify',type=Path)
    run(parser.parse_args())
    print('Wall seconds',perf_counter()-timer)
