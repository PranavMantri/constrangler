"""Re-pick 50 issues with ast-checked banned names (same shuffled order & repo quotas as select.py)."""
import json, random, collections
from funcs import edited_functions as hdr_funcs
from funcs_ast import edited_functions
rows=[json.loads(l) for l in open('verified.jsonl')]
cand=[]
for r in rows:
    if r['difficulty'] not in ('<15 min fix','15 min - 1 hour'): continue
    files={l.split(' b/')[-1] for l in r['patch'].splitlines() if l.startswith('diff --git')}
    if len(files)!=1: continue
    if not [n for _,n in hdr_funcs(r['patch'])]: continue
    cand.append(r)
random.seed(0); random.shuffle(cand)
quota=collections.Counter(c['repo'] for c in json.load(open('issues50.json')))
old={c['instance_id'] for c in json.load(open('issues50.json'))}
cand.sort(key=lambda r: r['instance_id'] not in old)   # prefer already-pulled ones
pick=[]; have=collections.Counter()
for r in cand:
    if have[r['repo']]>=quota[r['repo']]: continue
    fn=[n for n in edited_functions(r['instance_id'], r['patch']) if not n.startswith('__') and len(n)>=4]
    if not fn: print('skip',r['instance_id']); continue
    pick.append(dict(instance_id=r['instance_id'],repo=r['repo'],difficulty=r['difficulty'],ban=fn[:2],
                     ban_in_issue=[n for n in fn[:2] if n in r['problem_statement']]))
    have[r['repo']]+=1
    if len(pick)==50: break
json.dump(pick,open('issues50.json','w'),indent=1)
print(len(pick), collections.Counter(len(c['ban']) for c in pick), sum(bool(c['ban_in_issue']) for c in pick),'banned name in issue text')
print('new:', [c['instance_id'] for c in pick if c['instance_id'] not in old])
