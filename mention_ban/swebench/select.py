import json, random, collections
from funcs import edited_functions
rows=[json.loads(l) for l in open('verified.jsonl')]
cand=[]
for r in rows:
    if r['difficulty'] not in ('<15 min fix','15 min - 1 hour'): continue
    files={l.split(' b/')[-1] for l in r['patch'].splitlines() if l.startswith('diff --git')}
    if len(files)!=1: continue
    fn=[n for _,n in edited_functions(r['patch']) if not n.startswith('__') and len(n)>=4]
    fn=list(dict.fromkeys(fn))
    if not fn: continue
    cand.append(dict(instance_id=r['instance_id'],repo=r['repo'],difficulty=r['difficulty'],ban=fn[:2],
                     ban_in_issue=[n for n in fn[:2] if n in r['problem_statement']]))
print(len(cand),'candidates')
random.seed(0); random.shuffle(cand)
byrepo=collections.defaultdict(list)
for c in cand: byrepo[c['repo']].append(c)
N=50; tot=len(cand); pick=[]
for repo,cs in byrepo.items(): pick+=cs[:max(1,round(N*len(cs)/tot))]
pick=pick[:N] if len(pick)>=N else pick+[c for c in cand if c not in pick][:N-len(pick)]
json.dump(pick,open('issues50.json','w'),indent=1)
print(collections.Counter(c['repo'] for c in pick)); print(collections.Counter(len(c['ban']) for c in pick)); print(sum(bool(c['ban_in_issue']) for c in pick),'name a banned fn in issue')
for c in pick[:8]: print(c['instance_id'],c['ban'])
