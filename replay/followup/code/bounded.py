"""Study-only numerical amendment. Import in every worker before building any events."""
import numpy as np
from two_query_reference import Region
import study
from freeze import OUT,save,sha
import sys,json

def polygon(self):
    pts=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    active=np.ones(len(self.offsets),dtype=bool)
    for _ in range(len(active)):
        if not len(pts):return pts
        errors=self.slopes @ pts.T + self.offsets[:,None]
        worst=errors.max(axis=1)
        worst[~active]=-np.inf
        j=int(np.argmax(worst))
        if worst[j]<=2e-15:break
        active[j]=False
        v=errors[j]
        out=[]
        for i,p in enumerate(pts):
            h=(i+1)%len(pts)
            if v[i]<=0:out.append(p)
            if v[i]<0<v[h] or v[h]<0<v[i]:
                out.append(p+v[i]/(v[i]-v[h])*(pts[h]-p))
        pts=np.array(out).reshape(-1,2)
    if len(pts) and len(active):
        errors=self.slopes @ pts.T + self.offsets[:,None]
        tol=2e-15+64*np.finfo(float).eps*(1+abs(self.offsets)+abs(self.slopes).sum(axis=1))
        assert np.all(errors<=tol[:,None])
    return pts
Region.polygon.func=polygon
if __name__=='__main__':
    receipt={'amendment':'Initial first.jsonl stalled on the first large recipe pair with repeated polygon clipping before any completed rows were saved. Each affine constraint is now applied at most once by convexity. Recheck residuals against all constraints. All trial and analysis rules preserved. Run the full cohort from the beginning.',
             'original':sha(OUT/'registration.json'),'driver':sha(OUT/'bounded.py')}
    f=OUT/'amendment.json'
    if not f.exists():save(f,receipt)
    assert json.loads(f.read_text())==receipt
    if sys.argv[1]=='pilot':study.rehearsal()
    else:study.execute(sys.argv[1],int(sys.argv[2]))
