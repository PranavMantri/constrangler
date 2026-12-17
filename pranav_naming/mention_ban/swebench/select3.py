"""Run-2 issues: 1-file fix, difficulty 15min-1h or 1-4h, ast ban non-empty, ban NOT in problem statement. Harder first."""
import json, random, collections, re
from funcs import edited_functions as hdr_funcs
from funcs_ast import edited_functions
rows=[json.loads(l) for l in open('verified.jsonl')]
pool=[]
for r in rows:
    if r['difficulty'] not in ('15 min - 1 hour','1-4 hours'): continue
    files={l.split(' b/')[-1] for l in r['patch'].splitlines() if l.startswith('diff --git')}
    if len(files)!=1: continue
    names=[n for _,n in hdr_funcs(r['patch']) if not n.startswith('__') and len(n)>=4]
    if not names or any(re.search(rf'\b{re.escape(n)}\b', r['problem_statement']) for n in names): continue
    pool.append(r)
random.seed(1); random.shuffle(pool)
pool.sort(key=lambda r: r['difficulty']!='1-4 hours')
print(len(pool),'pre-candidates', collections.Counter(r['difficulty'] for r in pool))
pick=[]
for r in pool:
    fn=[n for n in edited_functions(r['instance_id'], r['patch']) if not n.startswith('__') and len(n)>=4]
    if not fn or any(re.search(rf'\b{re.escape(n)}\b', r['problem_statement']) for n in fn[:2]): continue
    pick.append(dict(instance_id=r['instance_id'],repo=r['repo'],difficulty=r['difficulty'],ban=fn[:2],ban_in_issue=[]))
    if len(pick)==50: break
json.dump(pick,open('issues50_run2.json','w'),indent=1)
print(len(pick), collections.Counter(c['difficulty'] for c in pick), collections.Counter(c['repo'] for c in pick))
old={c['instance_id'] for c in json.load(open('issues50.json'))}; print('overlap with run1', sum(c['instance_id'] in old for c in pick))
