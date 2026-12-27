"""Direct strip bounds from independent prefix vertices. No polygon clipping or scoring engine."""
import json,time
from functools import lru_cache
from itertools import product
import numpy as np
from trace_audit import recipe,load,simplex
from freeze import OUT,save
def checker(r,df,m,refine=False):
    foods=[recipe(m[c],df,False) for c in r['ids']]
    keys=sorted(set(foods[0][0]+foods[1][0]))
    lo,hi=np.array([df[k] for k in keys]).T
    @lru_cache(None)
    def mat(i,x):
        codes,_,j,l,h=foods[i]
        if x is not None:l=h=x
        v=simplex(len(codes),j,l,h)
        y=np.zeros((len(v),len(keys)))
        y[:,[keys.index(k) for k in codes]]=v
        return y
    def atoms(a):
        if a.startswith('share:'):
            l,h=foods['AB'.index(a.split(':')[1])][-2:]
            return [.75*l+.25*h,.25*l+.75*h]
        return [None]
    def build(a,x,b,y):
        fixed=[None,None]
        ix=[]
        for k,z in [(a,x),(b,y)]:
            if k=='stop':continue
            if z is None:ix.append(keys.index(k.split(':')[1]))
            else:fixed['AB'.index(k.split(':')[1])]=z
        coeff=(mat(0,fixed[0])[:,None,:]-mat(1,fixed[1])[None,:,:]).reshape(-1,len(keys))
        planes=[]
        for sign in (1,-1):
            u=coeff*sign
            first=u[:,ix[0]]*(hi[ix[0]]-lo[ix[0]]) if a.startswith('factor:') else np.zeros(len(u))
            last=u[:,ix[-1]]*(hi[ix[-1]]-lo[ix[-1]]) if b.startswith('factor:') else np.zeros(len(u))
            radius=(hi-lo)/2
            radius[ix]=0
            center=(hi+lo)/2
            center[ix]=lo[ix]
            base=u@center+abs(u)@radius+1e-12
            # An inequality with a comfortable full-box slack never binds.
            ids=base+np.maximum(first,0)+np.maximum(last,0)>-1e-12
            planes.append((base[ids],first[ids],last[ids]))
        return planes
    def bound(planes,l,h,certain):
        gap=np.zeros(len(l))
        for base,a,b in planes:
            if not len(base):return np.ones(len(l))
            pad=2e-13*(1+abs(a)+abs(b)+abs(base))
            z=base+(np.maximum if certain else np.minimum)(l[:,None]*a,h[:,None]*a)+(pad if certain else -pad)
            reject=(z[:,b==0]>=0).any(axis=1)
            left=np.max(-z[:,b<0]/b[b<0],axis=1,initial=0.)
            right=np.min(-z[:,b>0]/b[b>0],axis=1,initial=1.)
            gap+=np.where(reject,0.,np.maximum(0.,right-left))
        return np.minimum(gap,1.)
    def chord(planes,l,h,certain):
        # Bound direction lengths over a strip. Positive endpoint lengths imply
        # a feasible interpolated segment. At the midpoint select just one upper
        # and one lower face. The positive part of their difference is convex,
        # so its chord bounds the true length from above.
        left,right=np.zeros_like(l),np.zeros_like(h)
        for base,a,b in planes:
            if not len(base):return np.ones((2,len(l)))
            pad=2e-13*(1+abs(a)+abs(b)+abs(base))
            z=base+(pad if certain else -pad)
            def gaps(t):
                y=z+t[:,None]*a
                ok=(y[:,b==0]<0).all(axis=1)
                return ok,np.column_stack((np.ones(len(l)),-y[:,b>0]/b[b>0])),np.column_stack((np.zeros(len(l)),-y[:,b<0]/b[b<0]))
            ok1,u1,d1=gaps(l)
            ok2,u2,d2=gaps(h)
            if certain:
                s=u1.min(axis=1)-d1.max(axis=1)
                t=u2.min(axis=1)-d2.max(axis=1)
                ok=ok1 & ok2 & (s>0) & (t>0)
            else:
                ok=((z+np.minimum(l[:,None]*a,h[:,None]*a))[:,b==0]<0).all(axis=1)
                j=(u1+u2).argmin(axis=1)
                k=(d1+d2).argmax(axis=1)
                ix=np.arange(len(l))
                s=np.maximum(0.,u1[ix,j]-d1[ix,k])
                t=np.maximum(0.,u2[ix,j]-d2[ix,k])
            left+=np.where(ok,s,0.)
            right+=np.where(ok,t,0.)
        return np.stack([left,right])
    @lru_cache(None)
    def events(a,x):
        return [[build(a,x,b,y) for y in atoms(b)] for b in ['stop']+[c for c in r['actions'] if c!=a]]
    @lru_cache(None)
    def enclosure(a,n):
        parts=[]
        for x in atoms(a):
            evt=events(a,x)
            size=1 if x is not None else n
            largest=max(len(p[0]) for line in evt for e in line for p in e)
            batch=min(2048,500000//max(1,largest))
            sums=np.zeros(2)
            for start in range(0,size,batch):
                z=np.arange(start,min(size,start+batch))/size
                for i,certain in enumerate([True,False]):
                    fn=chord if refine else bound
                    vals=[sum(fn(e,z,z+1/size,certain) for e in line)/len(line) for line in evt]
                    if refine:
                        if certain:sums[i]+=np.maximum.reduce([v.mean(axis=0) for v in vals]).sum()
                        else:
                            # Near-horizontal active slopes can make an extrapolated
                            # chord extremely loose. Intersect integrated upper
                            # bounds with the independent whole-strip upper bound.
                            plain=[sum(bound(e,z,z+1/size,False) for e in line)/len(line) for line in evt]
                            sums[i]+=np.minimum(np.maximum.reduce(plain),np.maximum.reduce(vals).mean(axis=0)).sum()
                    else:sums[i]+=np.maximum.reduce(vals).sum()
            parts.append(sums/size)
        return np.mean(parts,axis=0)
    def top(scores):return next(i for i,v in enumerate(scores) if max(scores)-v<=1e-12)
    out=[]
    s=r['scores']['exact']
    if not s:return out
    p=top(s)
    for k in ['9','17']:
        q=top(r['scores'][k])
        if p==q:continue
        a,b=[r['actions'][j] for j in (p,q)]
        for n in ((256,2048,16384,32768) if refine else (64,512,4096,32768)):
            l,h=enclosure(a,n)
            u,v=enclosure(b,n)
            assert l-1e-10<=s[p]<=h+1e-10 and u-1e-10<=s[q]<=v+1e-10
            if l-v>1e-8:break
        out.append(dict(pair=r['ids'],panel=r['panel'],nodes=k,analytical=a,grid=b,estimated_loss_pp=100*(s[p]-s[q]),
                        lower_pp=100*(l-v),upper_pp=100*(h-u),strips=n,separated=bool(l-v>1e-8)))
    return out
if __name__=='__main__':
    t=time.perf_counter()
    df,m,_=load()
    rows=[json.loads(l) for l in (OUT/'final.jsonl').read_text().splitlines()]
    import sys
    refine='--chord' in sys.argv
    result=[item for r in rows if r['variant']=='base' for item in checker(r,df,m,refine)]
    print(len(result),sum(x['separated'] for x in result),time.perf_counter()-t)
    save(OUT/('grid-chord.json' if refine else 'grid-audit.json'),result)
