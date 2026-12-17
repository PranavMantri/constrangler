import json, random, collections, sys
d=sys.argv[1]
S=[json.loads(l) for l in open(f'{d}/scored.jsonl')]
I={c['instance_id']:c for c in json.load(open('issues50.json'))}
R={(r['instance_id'],r['arm']):r for r in map(json.loads,open(f'{d}/results.jsonl'))}
for s in S:
    r=R[(s['instance_id'],s['arm'])]; s['tokens']=r.get('prompt_tokens',0)+r.get('completion_tokens',0)
by=collections.defaultdict(dict)
for s in S: by[s['instance_id']][s['arm']]=s
def boot(x,n=4000):
    random.seed(0); m=sum(x)/len(x); b=sorted(sum(random.choices(x,k=len(x)))/len(x) for _ in range(n)); return f'{m:+.1f} [{b[int(.025*n)]:+.1f}, {b[int(.975*n)]:+.1f}]'
for name,keep in [('all',lambda i:True),('issue names fn',lambda i:bool(I[i]['ban_in_issue'])),('issue does not',lambda i:not I[i]['ban_in_issue'])]:
    ids=[i for i in by if keep(i) and all(a in by[i] for a in ('note','ban','neutral'))]
    print(f'== {name} (n={len(ids)})')
    for k in ['resolved','named','edits_banned','steps','thought_words','tokens']:
        sc=100 if k in ('resolved','named','edits_banned') else 1
        mean={a:sc*sum(float(by[i][a][k]) for i in ids)/len(ids) for a in ('note','ban','neutral')}
        print(f"  {k:14s} note {mean['note']:9.1f} ban {mean['ban']:9.1f} neutral {mean['neutral']:9.1f} | ban-note {boot([sc*(float(by[i]['ban'][k])-float(by[i]['note'][k])) for i in ids])} | neut-note {boot([sc*(float(by[i]['neutral'][k])-float(by[i]['note'][k])) for i in ids])}")
