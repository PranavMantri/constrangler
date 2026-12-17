"""Read a previously extracted Dec17 directory without modifying it."""
import json,sys,hashlib,csv,statistics,random
from pathlib import Path
from collections import defaultdict
root=Path(sys.argv[1])
base=Path(__file__).resolve().parent
run=root/'runs/v5_control'
def read(p):return json.loads(p.read_text())
assert __debug__
for n in ['study.py','protocol.py','manifest.json']:
    assert (base/n).read_bytes()==(root/n).read_bytes()
for n in ['control_protocol.json','l0_calibration.json','control_budget.json']:
    assert read(base/'history'/n)==read(run/n)
print('archived script matches budget hash:',hashlib.sha256((root/'run_control.py').read_bytes()).hexdigest()==read(run/'control_budget.json')['runner_sha256'])
events=defaultdict(list)
for l in (run/'spend.jsonl').read_text().splitlines():
    r=json.loads(l)
    events[r['trajectory']].append(r)
print('total estimated',sum(e['estimated_usd'] for v in events.values() for e in v))
rows=[]
for i in read(base/'manifest.json')['issues'][1:]:
    iid=i['instance_id']
    for a in ['D0r','L0','D3r']:
        p=run/iid/a
        r=read(p/'result.json')
        t=read(p/'trajectory.json')
        e=events['v5_control/'+iid+'/'+a]
        assert (r['instance_id'],r['arm'],r['steps'])==(iid,a,len(e))
        assert sum(x['usage']['prompt_tokens'] for x in e)==r['input_tokens']
        assert sum(x['usage']['completion_tokens'] for x in e)==r['output_tokens']
        assert read(run/'control_protocol.json')['arms'][a]['rule'] in t['messages'][0]['content']
        assert r['patch']==bool(t['info']['submission'].strip())==r['official']
        if r['patch']:
            reports=[read(x) for x in p.glob('evaluation_*/*.study.json')]
            assert any(iid in x['resolved_ids' if r['success'] else 'unresolved_ids'] for x in reports)
            assert not any(iid in x['unresolved_ids' if r['success'] else 'resolved_ids'] for x in reports)
        else:assert r['success']==0
        rows.append(dict(issue=iid,arm=a,first=e[0]['usage']['prompt_tokens'],steps=len(e),tokens=r['input_tokens']+r['output_tokens'],cost=sum(x['estimated_usd'] for x in e),official=int(r['official']),success=r['success']))
with open(sys.argv[2],'w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
d={a:[x for x in rows if x['arm']==a] for a in ['D0r','L0','D3r']}
print('equal first',sum(x['first']==y['first'] for x,y in zip(d['D3r'],d['L0'])))
for a,v in d.items():
    print(a,{k:sum(x[k] for x in v) for k in list(v[0])[3:]})
for a,b in [('D3r','L0'),('L0','D0r'),('D3r','D0r')]:
    dif=[x['steps']-y['steps'] for x,y in zip(d[a],d[b])]
    rng=random.Random(4705)
    bs=sorted(sum(rng.choices(dif,k=50))/50 for _ in range(20000))
    print(a,b,statistics.mean(dif),bs[500],bs[19499])
