"""Outcome-blind schedules. No network on import or dry run."""
import json,csv,random,hashlib,os,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
S=ROOT/'state'
def check(ok,msg):
    if not ok:raise RuntimeError(str(msg))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
    p.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile('w',dir=p.parent,delete=False) as f:
        json.dump(v,f,sort_keys=True,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    os.fsync(fd)
    os.close(fd)
def freeze(p,v):
    if p.exists():check(read(p)==v,'Drift: '+str(p))
    else:put(p,v)
M=read(ROOT/'manifest.json')
models={'DeepSeek':'deepseek/deepseek-v4.1-flash','Gemma':'google/gemma-4-26b-a4b-it','GLM':'zai-org/glm-5.2-maas'}
arms=['L0','D0r','D3r']
sizes=[10,15,20,25,40,50]
def core():
    rows=list(csv.DictReader((ROOT/'balance_manifest.csv').read_text().splitlines()))
    rng=random.Random(47052605)
    out=[]
    for j,q in enumerate(M['issues'][1:],1):
        order=rng.sample(arms,3)
        check(sorted(q['order'])==['D'+str(i) for i in range(9)],'arms')
        for f in ['DeepSeek','Gemma'][::1 if j%2 else -1]:
            block=[r for r in rows if int(r['issue_index'])==j and r['family']==f]
            check(len(block)==12,'block')
            for k,r in enumerate(block):
                check((r['instance_id'],r['base_commit'],r['model'],r['arm'],int(r['seed']),int(r['position']),r['pilot'],r['study'])==
                    (q['instance_id'],q['base_commit'],models[f],(q['order']+order)[k],4705 if k<9 else 4706,k+1 if k<9 else k-8,str(j<=3),('V4' if k<9 else 'L0')+'_extension'),'manifest')
                out.append(['core',j,f,q['instance_id'],r['arm'],int(r['seed'])])
    check(len(rows)==len(out)==1200 and len({(r[2],r[3],r[4]) for r in out})==1200,'coverage')
    return out
def panel():
    rng=random.Random(47052607)
    out=[]
    for j,q in enumerate(rng.sample(M['issues'][1:],10),1):
        a=rng.sample(['D1','D2','D4','D5','D6','D7','D8'],7)
        for f in rng.sample(list(models),3):
            out.extend([['panel',j,f,q['instance_id'],x,4706] for x in a])
    return out
def fresh(rows,extra=()):
    exclude=set(read(ROOT/'exclude.json'))|set(extra)
    pool=sorted([r for r in rows if r['instance_id'] not in exclude],key=lambda r:r['instance_id'])
    check(len(pool)>=50,'small pool')
    check(len(set(r['instance_id'] for r in rows))==len(rows)==500,'revision or duplicates')
    rng=random.Random(47052606)
    sample=rng.sample(pool,50)
    out=[]
    for j,q in enumerate(sample,1):
        order=rng.sample(arms,3)
        for f in rng.sample(list(models),3):
            out.extend([['fresh',j,f,q['instance_id'],a,4706] for a in order])
    return sample,out,len(pool)
def prepare(n,extra):
    from datasets import load_dataset
    rows=list(load_dataset('princeton-nlp/SWE-bench_Verified',revision=M['revision'],split='test'))
    check(set(read(ROOT/'exclude.json'))<={x['instance_id'] for x in rows},'exclusions')
    sample,out,total=fresh(rows,extra)
    check(n in sizes,'size')
    freeze(S/'fresh_gold.json',sample[:n])
    freeze(S/'fresh.json',dict(n=n,extra=extra,pool=total,revision=M['revision'],seed=47052606,
        gold=sha(S/'fresh_gold.json'),issues=[{k:r[k] for k in ['instance_id','repo','problem_statement','base_commit']} for r in sample[:n]],schedule=out[:9*n]))
def verify():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        check(h==sha(ROOT/p),p)
    for p,h in read(ROOT/'images/protocol.json')['files'].items():
        if p in ['study.py','protocol.py','manifest.json']:check(h==sha(ROOT/p),p)
    check(sha(ROOT/'evaluator_only/verified.json')==M['evaluator_sha256'],'gold')
    for q,r in zip(M['issues'],read(ROOT/'evaluator_only/verified.json'),strict=True):
        check(all(q[k]==r[k] for k in ['instance_id','base_commit','problem_statement']),'dataset')
        im=read(ROOT/'images'/(q['instance_id']+'.image.json'))
        check(im['digest'].startswith('sha256:') and q['instance_id'].replace('__','_1776_') in im['tag'],'image')
    check(read(ROOT/'panel.json')==panel(),'panel')
    print('Core',len(core()),'pilot',len(core()[:72]),'panel',len(panel()),'fresh (synthetic IDs)',len(fresh([dict(instance_id=str(i)) for i in range(500)])[1]))
