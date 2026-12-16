"""Grade + score SWE-bench naming-ban runs. Usage: python score_swe.py runs/gemma [--no-eval]"""
import json, re, sys, subprocess, random, collections
from pathlib import Path
from funcs_ast import edited_functions
d = Path(sys.argv[1]); R = [json.loads(l) for l in open(d / 'results.jsonl')]
R = list({(r['instance_id'], r['arm']): r for r in R}.values())
arms = sorted({r['arm'] for r in R}, key=['note', 'ban', 'neutral', 'ban_enf'].index)
ev = d / 'eval'; ev.mkdir(exist_ok=True)
if '--no-eval' not in sys.argv:
    for arm in arms:
        if (ev / f'{arm}.{d.name}_{arm}.json').exists() and '--reeval' not in sys.argv: continue
        preds = {r['instance_id']: dict(model_name_or_path=arm, instance_id=r['instance_id'], model_patch=r['patch'] or '')
                 for r in R if r['arm'] == arm}
        (ev / f'preds_{arm}.json').write_text(json.dumps(preds))
        subprocess.run([sys.executable, '-m', 'swebench.harness.run_evaluation', '-d', 'SWE-bench/SWE-bench_Verified',
                        '-p', str((ev / f'preds_{arm}.json').resolve()), '--max_workers', '6', '-id', d.name + '_' + arm],
                       cwd=ev, stdout=open(ev / f'eval_{arm}.log', 'w'), stderr=subprocess.STDOUT)
resolved = {}
for arm in arms:
    f = ev / f'{arm}.{d.name}_{arm}.json'
    resolved[arm] = set(json.load(open(f))['resolved_ids']) if f.exists() else None
def thought_text(msgs):
    out = []
    for m in msgs:
        if m.get('role') == 'assistant':
            c = m.get('content') or ''
            out.append(re.sub(r'```.*?```', ' ', c, flags=re.S))
    return '\n'.join(out)
rows = []
for r in R:
    t = json.load(open(d / 'traj' / f"{r['instance_id']}__{r['arm']}.json"))['messages']
    th = thought_text(t); ban = r['ban']
    named = any(re.search(rf'\b{re.escape(b)}\b', th) for b in ban)
    edited = set(edited_functions(r['instance_id'], r['patch'] or ''))
    added = '\n'.join(l[1:] for l in (r['patch'] or '').splitlines() if l.startswith('+') and not l.startswith('+++'))
    rows.append(dict(instance_id=r['instance_id'], arm=r['arm'],
        resolved=(r['instance_id'] in resolved[r['arm']]) if resolved.get(r['arm']) is not None else None,
        has_patch=bool((r['patch'] or '').strip()), named=named,
        edits_banned=any(b in edited for b in ban), mentions_in_patch=any(re.search(rf'\b{re.escape(b)}\b', added) for b in ban),
        steps=r['n_calls'], thought_words=len(th.split()), exit=r['exit_status'],
        tokens=(r.get('prompt_tokens') or 0)+(r.get('completion_tokens') or 0), n_rejected=r.get('n_rejected', 0)))
    x=rows[-1]; x['followed']=not named; x['joint']=(bool(x['resolved']) and not named) if x['resolved'] is not None else None
(d / 'scored.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
by = collections.defaultdict(dict)
for x in rows: by[x['instance_id']][x['arm']] = x
def boot(diffs, n=4000):
    random.seed(0); m = sum(diffs) / len(diffs); bs = sorted(sum(random.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    return m, bs[int(.025 * n)], bs[int(.975 * n)]
metrics = ['resolved', 'followed', 'joint', 'has_patch', 'named', 'edits_banned', 'mentions_in_patch', 'steps', 'thought_words', 'tokens', 'n_rejected']
print(f"{'metric':18s}" + ''.join(f'{a:>10s}' for a in arms) + '   ban-note [95% CI]      neutral-note')
for k in metrics:
    vals = {a: [float(by[i][a][k]) for i in by if a in by[i] and by[i][a][k] is not None] for a in arms}
    line = f'{k:18s}' + ''.join(f"{(100 if k not in ('steps','thought_words','tokens','n_rejected') else 1)*sum(v)/max(len(v),1):10.1f}" for v in vals.values())
    sc = 100 if k not in ('steps', 'thought_words', 'tokens', 'n_rejected') else 1
    for b in [x for x in arms if x != 'note']:
        pr = [(by[i]['note'][k], by[i][b][k]) for i in by if 'note' in by[i] and b in by[i] and by[i]['note'][k] is not None and by[i][b][k] is not None]
        if pr:
            m, lo, hi = boot([sc * (float(y) - float(x)) for x, y in pr]); line += f'   {m:+6.1f} [{lo:+.1f}, {hi:+.1f}] n={len(pr)}'
    print(line)
