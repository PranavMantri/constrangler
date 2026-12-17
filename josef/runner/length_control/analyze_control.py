"""Analyse the length-matched control and replicate generations (no API calls).

Usage: python analyze_control.py <V4 kit dir containing runs/v4_vertex and runs/v5_control> <out dir>
Key contrasts (paired by issue, 6,000 percentile-bootstrap draws, seed 470509, nominal 95% intervals):
  D3r - L0  primary contemporaneous same-seed contrast; D3-L0 historical comparison only
  L0 - D0   effect of instruction length alone
  D3r - D0r the main effect re-estimated on fresh generations (seed 4706)
  pooled    mean(D3, D3r) - mean(D0, D0r)
Realized prompt-length match: first_prompt_tokens (D3 - L0 should be ~0; D3 - D0 is 51 in V4).
Replicate reliability: correlation of turns and agreement of success between D0/D0r and D3/D3r.
Unknown success (no official score) is scored 0, as in the paper, and counted in the output.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
manifest = json.loads((root / 'manifest.json').read_text()); ids = [x['instance_id'] for x in manifest['issues'][1:]]
H = 50
rows = []
for iid in ids:
    for arm, tree in [('D0', 'v4_vertex'), ('D3', 'v4_vertex'), ('L0', 'v5_control'), ('D0r', 'v5_control'), ('D3r', 'v5_control')]:
        f = root / 'runs' / tree / iid / arm / 'result.json'
        if not f.exists(): continue
        r = json.loads(f.read_text()); tj = f.parent / 'turns.json'
        if not isinstance(r.get('steps'), (int,float)) or not isinstance(r.get('input_tokens'), (int,float)) or not isinstance(r.get('output_tokens'), (int,float)):
            print('Missing resource fields, not treated as zero:', iid, arm, file=sys.stderr); continue
        first = (json.loads(tj.read_text()) or [{}])[0].get('input_tokens') if tj.exists() else None
        rows.append(dict(instance_id=iid, arm=arm, unknown=r.get('success') is None, success=int(r.get('success') or 0),
                         steps=r.get('steps'), tokens=(r.get('input_tokens') or 0) + (r.get('output_tokens') or 0),
                         cost=r.get('recorded_cost_usd'), first_prompt_tokens=first))
d = pd.DataFrame(rows); d['auc_steps'] = d.success * (1 - d.steps / H).clip(lower=0)
summary = d.groupby('arm').agg(n=('steps', 'size'), solved=('success', 'sum'), unknown=('unknown', 'sum'), turns=('steps', 'mean'),
                               tokens=('tokens', 'mean'), cost=('cost', 'mean'), auc_steps=('auc_steps', 'mean'),
                               first_prompt_tokens=('first_prompt_tokens', 'mean'))
w = d.pivot(index='instance_id', columns='arm')
rng = np.random.default_rng(470509); con = []
def diff(metric, a, b):
    if isinstance(a, tuple): x = w[metric][list(a)].mean(1, skipna=False)
    else: x = w[metric][a]
    if isinstance(b, tuple): y = w[metric][list(b)].mean(1, skipna=False)
    else: y = w[metric][b]
    return (x - y).dropna()
for name, a, b in [('D3r-L0', 'D3r', 'L0'), ('L0-D0r', 'L0', 'D0r'), ('D3-L0', 'D3', 'L0'), ('L0-D0', 'L0', 'D0'), ('D3-D0', 'D3', 'D0'), ('D3r-D0r', 'D3r', 'D0r'), ('pooled', ('D3', 'D3r'), ('D0', 'D0r'))]:
    if not all(c in w['steps'] for c in (a if isinstance(a, tuple) else (a,)) + (b if isinstance(b, tuple) else (b,))): continue
    for metric in ['steps', 'tokens', 'success', 'auc_steps', 'cost', 'first_prompt_tokens']:
        x = diff(metric, a, b).to_numpy(float)
        if not len(x): continue
        boot = x[rng.integers(0, len(x), (6000, len(x)))].mean(1, skipna=False); lo, hi = np.quantile(boot, [.025, .975])
        con.append(dict(contrast=name, metric=metric, n=len(x), delta=x.mean(), lo=lo, hi=hi))
con = pd.DataFrame(con)
rel = []
for a, b in [('D0', 'D0r'), ('D3', 'D3r')]:
    if a in w['steps'] and b in w['steps']:
        j = w[['steps', 'success']].xs(a, axis=1, level=1).join(w[['steps', 'success']].xs(b, axis=1, level=1), lsuffix='_a', rsuffix='_b').dropna()
        rel.append(dict(pair=f'{a}/{b}', n=len(j), steps_spearman=j.steps_a.corr(j.steps_b, method='spearman'),
                        success_agreement=(j.success_a == j.success_b).mean(), mean_abs_steps_diff=(j.steps_a - j.steps_b).abs().mean()))
rel = pd.DataFrame(rel)
summary.to_csv(out / 'control_arms.csv'); con.to_csv(out / 'control_contrasts.csv', index=False); rel.to_csv(out / 'control_reliability.csv', index=False)
pd.set_option('display.width', 160); print(summary.round(4)); print(con.round(4).to_string(index=False)); print(rel.round(3).to_string(index=False))
