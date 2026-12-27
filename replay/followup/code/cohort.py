from collections import Counter, defaultdict
from decimal import Decimal
import csv,random,json,re
from freeze import ROOT,OUT,save,sha
raw=ROOT/'data/raw/Recipes_WWEIA_FCID_0510.csv'
archive=ROOT/'historical_preflight/results/windows-stage18'
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def cohort():
    current=set()
    earlier=set()
    mass=defaultdict(lambda:defaultdict(Decimal))
    bad=set()
    for r in read(raw):
        c=r['Food_Code']
        if r['WWEIA_0510_IND']=='1':current.add(c)
        if '1' in [r['CSFII_9498_IND'],r['WWEIA_9904_IND']]:earlier.add(c)
        if r['Mod_Code']!='0':continue
        if not (r['FCID_Code'] and r['Commodity_Weight']):
            bad.add(c)
            continue
        x=Decimal(r['Commodity_Weight'])
        if x>0:mass[c][str(int(Decimal(r['FCID_Code'])))]+=x
    keys={str(int(Decimal(r['code']))) for r in read(archive/'generated/Stage18_6_FCID_Factor_Variability_Audit.csv')}
    prior={r[k] for r in read(archive/'inputs/Stage18_1_FCID_Action_Results.csv') for k in ['food_A','food_B']}
    files=sorted((ROOT/'results/current').rglob('design.json'))
    for f in files:prior.update(re.findall(r'(?<![0-9])[0-9]{8}(?![0-9])',f.read_text(encoding='utf-8-sig')))
    def signature(c):return tuple(sorted(mass[c],key=lambda k:(-mass[c][k],int(k))))
    def profile(c):
        s=sum(mass[c].values())
        return tuple((k,round(mass[c][k]/s,12)) for k in signature(c))
    seen={profile(c) for c in current if c in mass}
    oldkeys={signature(c) for c in current if c in mass}
    counts=Counter()
    groups=defaultdict(list)
    for c in sorted(earlier-current):
        if c in prior:reason='prior id'
        elif c in bad or c not in mass:reason='incomplete records'
        elif not 2<=len(mass[c])<=12:reason='size'
        elif not set(mass[c])<=keys:reason='mapping'
        elif profile(c) in seen:reason='duplicate composition'
        else:
            seen.add(profile(c))
            groups[('small' if len(mass[c])<=8 else 'large',c[:2])].append(c)
            reason='eligible'
        counts[reason]+=1
    rng=random.Random(941231)
    pairs=[]
    for (panel,cat),codes in sorted(groups.items()):
        rng.shuffle(codes)
        for a,b in zip(codes[::2],codes[1::2]):
            pairs.append(dict(panel=panel,category=cat,ids=[a,b],new_order=all(signature(c) not in oldkeys for c in [a,b])))
    design=dict(source=sha(raw),files={f.relative_to(ROOT).as_posix():sha(f) for f in files},historical_only=len(earlier-current),
                counts=counts,unpaired=counts['eligible']-2*len(pairs),pairs=pairs)
    return design,mass
if __name__=='__main__':
    design,_=cohort()
    print(design['historical_only'],design['counts'],design['unpaired'])
    for panel in ['small','large']:
        block=[p for p in design['pairs'] if p['panel']==panel]
        print(panel,len(block),len({p['category'] for p in block}),sum(p['new_order'] for p in block))
    f=OUT/'cohort.json'
    if not f.exists():save(f,design)
    assert json.loads(f.read_text())==design
