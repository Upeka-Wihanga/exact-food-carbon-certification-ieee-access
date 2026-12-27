"""Verify the package and recalculate paired outcomes, optionally from provider files."""
import argparse,hashlib,json,os,shutil,subprocess,sys,zipfile
from pathlib import Path
home=Path(__file__).resolve().parent
base=home/'evidence/Provider_Replay_Fresh_Review_2026-12-12.zip'
def digest(b):return hashlib.sha256(b).hexdigest()
def load(n):return json.loads((home/n).read_text(encoding='utf8'))
def integrity():
    assert __debug__, 'Run without -O'
    hashes=load('SHA256SUMS.json')['files']
    for n,h in hashes.items():assert digest((home/n).read_bytes())==h,n
    with zipfile.ZipFile(base) as z:
        assert z.testzip() is None
        old=json.loads(z.read('SHA256SUMS.json'))['files']
        for n,h in old.items():assert digest(z.read(n))==h,n
        print('Verified',len(hashes),'supplement files and',len(old),'provider archive payloads.')
def quick():
    sys.path.insert(0,str(home/'followup/code'))
    from verify import verify
    rows=[]
    for line in (home/'followup/evidence/trials.jsonl').read_text().splitlines():
        r=json.loads(line)
        rows.append(r)
    sums=load('followup/evidence/summary.json')
    assert len(rows)==376 and verify(sums,rows)==144
    grid=load('followup/evidence/grid.json')
    assert len(grid)==40 and len({v['pair'] for v in grid})==25
    for t in grid:
        assert 1e-6<t['lower_pp']<=t['estimated_loss_pp']<=t['upper_pp']
        assert any(r['pair']==t['pair'] and abs(r['loss_pp']-t['estimated_loss_pp'])<1e-10 for r in sums[t['panel']]['grid'][t['nodes']]['changes'])
    print('Verified 144 paired estimates and intervals plus 40 recorded loss bounds. No raw input simulation in quick mode.')
def full(providers,work,workers):
    assert 1<=workers<=32
    if os.name=='nt' and len(str(work))>155:
        raise SystemExit("Please use a shorter --work path, for example C:/review/run1. Long paths can prevent Windows from writing the regenerated FCID tables.")
    work.mkdir(parents=True,exist_ok=False)
    inputs=work/'data/raw'
    inputs.mkdir(parents=True)
    files=load('followup/provider-manifest.json')['files']
    for row in files:
        f=providers/row['expected_filename']
        assert digest(f.read_bytes())==row['sha256'],f
        shutil.copyfile(f,inputs/f.name)
    with zipfile.ZipFile(base) as nested:
        for n in nested.namelist():
            if n.startswith(('src/food_carbon_cert/','scripts/')) and n.endswith('.py'):
                dst=(work/n).resolve()
                assert dst.is_relative_to(work)
                dst.parent.mkdir(parents=True,exist_ok=True)
                dst.write_bytes(nested.read(n))
    task=work/'enhancement-study'
    shutil.copytree(home/'followup/code',task,ignore=shutil.ignore_patterns('__pycache__'))
    scripts=work/'scripts'
    folder=work/'historical_preflight/results/windows-stage18'
    pairs=folder/'inputs/Stage18_1_FCID_Action_Results.csv'
    factors=folder/'generated/Stage18_6_FCID_Factor_Variability_Audit.csv'
    for f in [pairs,factors]:f.parent.mkdir(parents=True)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(n) for n in [work/'src',scripts,scripts/'stage26']),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def call(*args):subprocess.run([sys.executable,'-B',*map(str,args)],env=env,cwd=work,check=True)
    a,b=inputs/'Recipes_WWEIA_FCID_0510.csv',inputs/'dataFIELDv1.0.xlsx'
    call(scripts/'regenerate_frozen_fcid_pair_index.py',a,b,pairs)
    call(scripts/'regenerate_fcid_factor_table.py',a,b,pairs,factors)
    call(task/'simulate.py',workers)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--providers',type=Path)
    p.add_argument('--work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if bool(a.providers)!=bool(a.work):p.error('--providers and --work must be supplied together')
    integrity()
    quick()
    if a.providers:full(a.providers.resolve(),a.work.resolve(),a.workers)
