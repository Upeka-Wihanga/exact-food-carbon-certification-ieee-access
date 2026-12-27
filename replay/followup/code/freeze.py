from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'enhancement-study'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,obj):
    with f.open('x',encoding='utf8') as stream:json.dump(obj,stream,indent=2,sort_keys=True,allow_nan=False)
def check():
    checks=ROOT/'IEEE Access - Supervisor Handoff v1.1.2/Checksums.json'
    hashes=json.loads(checks.read_text(encoding='utf-8-sig'))
    for p,h in list(hashes.items()):
        f=ROOT/Path(p.replace(chr(92),'/'))
        assert sha(f)==h
        if 'LaTeX' not in p:
            copy=ROOT/'Final Word Review - Supervisor Handoff v1.1.2'/f.name
            assert sha(copy)==h
            hashes[str(copy.relative_to(ROOT))]=h
            if f.suffix=='.zip':assert zipfile.ZipFile(f).testzip() is None
    for row in json.loads((ROOT/'data/manifests/source_files.json').read_text())['files']:
        f=ROOT/row['local_expected_path']
        assert sha(f)==row['sha256']
        hashes[row['local_expected_path']]=sha(f)
    for path in ['src/food_carbon_cert','scripts/stage26']:
        for f in (ROOT/path).rglob('*.py'):hashes[str(f.relative_to(ROOT))]=sha(f)
    for f in [checks,ROOT/'historical_preflight/results/windows-stage18/generated/Stage18_6_FCID_Factor_Variability_Audit.csv',ROOT/'historical_preflight/results/windows-stage18/inputs/Stage18_1_FCID_Action_Results.csv']:
        hashes[str(f.relative_to(ROOT))]=sha(f)
    file=OUT/'baseline.json'
    if not file.exists():save(file,hashes)
    assert json.loads(file.read_text())==hashes
    print('Baseline OK',len(hashes),sha(file))
if __name__=='__main__':check()
