"""Resample complete issues, preserving model and prompt pairing."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

root = Path(__file__).resolve().parents[1]
out = root/'outputs'
out.mkdir(exist_ok=True)
runs = pd.read_csv(root/'inputs/runs_2546.csv')
v4 = runs[runs.study=='V4']
arms = ['D'+str(i) for i in range(1,9)]
tests = dict(structured=(arms,['D0']), headings=(['D1','D2'],['D3','D8']),
             order=(['D2','D8'],['D1','D3']), matched=(['D3r'],['L0']),
             padding=(['D0r'],['L0']))
tests.update({a:([a],['D0']) for a in arms})
tests.update({a+'_vs_D1':([a],['D1']) for a in arms[3:7]})
rng = np.random.default_rng(4705)
results = []
for metric in ['steps','tokens','success']:
    frame = runs[runs.study!='V3']
    for scope in ['all','DeepSeek','Gemma','GLM']:
        d = frame if scope=='all' else frame[frame.family==scope]
        table = d.pivot(index='issue',columns=['family','arm'],values=metric)
        def side(names):
            return table.loc[:,table.columns.get_level_values('arm').isin(names)].mean(axis=1,skipna=False)
        for test,(first,second) in tests.items():
            pairs = pd.concat([side(first),side(second)],axis=1).dropna().values
            def delta(w):
                x,y = w.mean(axis=-2).T
                return 100*(x-y) if metric=='success' else 100*(x/y-1)
            idx = rng.integers(len(pairs),size=(10000,len(pairs)))
            ci = np.percentile(delta(pairs[idx]),[2.5,97.5])
            results.append([scope,metric,test,len(pairs),*pairs.mean(0),delta(pairs),*ci])
summary = pd.DataFrame(results,columns='scope metric test issues treatment control delta low high'.split())
summary.to_csv(out/'contrasts.csv',index=False)
headline = summary.query('scope=="all" and test=="structured"')
print(headline.round(3).to_string(index=False))
assert np.allclose(headline.delta,[-32.49,-26,9.49],atol=.01)

# Two-sided paired tests, Holm correction across 84 pairs per outcome.
for metric in ['success','tokens','steps']:
    rows = []
    for family,group in v4.groupby('family'):
        table = group.pivot(index='issue',columns='arm',values=metric)
        for a,b in combinations(arms,2):
            difference = (table[a]-table[b]).dropna()
            nz = difference[difference!=0]
            p = 1.0
            if len(nz):
                if metric=='success':
                    p = binomtest((nz>0).sum(),len(nz),.5).pvalue
                else:
                    p = wilcoxon(difference).pvalue
            rows.append([family,a,b,len(difference),difference.mean(),p])
    df = pd.DataFrame(rows,columns='family a b n mean_difference p'.split()).sort_values('p')
    df['holm'] = (df.p*np.arange(len(df),0,-1)).cummax().clip(upper=1)
    df.to_csv(out/f'pairs_{metric}.csv',index=False)
    print(metric,'significant pairs',sum(df.holm<.05))

for name in ['reference','adapt']:
    choices = pd.read_csv(root/f'router/results_{name}/choices.csv')
    subset = choices[choices.lam==2]
    assert subset.groupby('method').size().eq(141).all()
    assert subset.issue.nunique()==47 and subset.groupby('issue').fold.nunique().max()==1
    policy = subset.groupby('method').agg(solved=('success','sum'),tokens=('tokens','mean'),utility=('utility','mean'))
    policy.to_csv(out/f'{name}.csv')
    print(policy.round(4))
    if name=='reference':
        assert policy.loc[['mlp_issue','model_static','oracle'],'solved'].tolist()==[79,80,108]
