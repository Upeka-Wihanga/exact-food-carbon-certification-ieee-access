"""Launch the unchanged study with bounded clipping and exact Decimal share transport."""
import bounded,study,sys,json
from food_carbon_cert.stage26 import LatentObservations
from freeze import OUT,save,sha
old_make=study.make
old_normalize=study.normalized_observation
def make(pair,masses,reg):
    s,wt=old_make(pair,masses,reg)
    for f,m in zip((s.food_a,s.food_b),masses):
        exact=m[f.factor_keys[f.selected_rank-1]]/sum(m.values())
        assert f.share_interval.contains(exact)
        reveals[f.recipe_id]=exact
    return s,wt
reveals={}
original=study.observations
def scenarios(s,wa,wb,worlds):
    for obs,truth in original(s,wa,wb,worlds):
        yield LatentObservations(reveals[s.food_a.recipe_id],reveals[s.food_b.recipe_id],obs.factors),truth
study.make=make
study.observations=scenarios
study.normalized_observation=lambda s,a,x:old_normalize(s,a,float(x))
if __name__=='__main__':
    rec={'amendment':'Guard correctly stopped at record index 125. Recipe 92541120 has rank mass exactly 1/3 on a closed endpoint. Float spelling 0.3333333333333333 fell below its Decimal bound. Carry source Decimal ratios through containment and observation for all pairs. Use float coordinates for numerical integration as before. No tolerance relaxation. Discard incomplete run, rerun every case and check prefix.',
         'driver':sha(OUT/'run.py'),'previous':sha(OUT/'amendment.json'),'bounded':sha(OUT/'bounded.py')}
    f=OUT/'amendment2.json'
    if not f.exists():save(f,rec)
    assert json.loads(f.read_text())==rec
    assert sha(OUT/'bounded.py')==json.loads((OUT/'amendment.json').read_text())['driver']
    study.execute(sys.argv[1],int(sys.argv[2]))
