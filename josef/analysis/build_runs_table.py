"""Offline tables. Run with Python 3, numpy and pandas from any directory."""
from pathlib import Path
import os,numpy as np,pandas as pd
os.chdir(Path(__file__).resolve().parent.parent)
out=Path('inputs')
a=pd.read_csv('inputs/history.csv')
a=a[(a.family=='GLM')|(a.study=='V3')].copy()
a.loc[a.success_unknown,'success']=np.nan
x=pd.read_csv(out/'extension_1196.csv').rename(columns=dict(instance_id='issue',exit='stop',recorded_cost_usd='cost'))
x['tokens']=x.input_tokens+x.output_tokens
x['provider']='Vertex-NLP'
x['study']=np.where(x.arm.isin(['D0r','D3r','L0']),'L0','V4')
cols='study family provider issue arm steps tokens cost success stop'.split()
z=pd.concat([a[cols],x[cols]],ignore_index=True)
keys=['study','family','issue','arm']
assert len(z)==2546 and z.success.count()==2545 and not z.duplicated(keys).any()
assert z.issue.nunique()==100
z.to_csv(out/'runs_2546.csv',index=False)
missing=[]
for study,names in [('V3',['C'+str(i) for i in range(5)]),('V4',['D'+str(i) for i in range(9)]),('L0',['L0','D0r','D3r'])]:
 t=z[z.study==study]
 assert t.issue.nunique()==50
 for f in sorted(z.family.unique()):
  for issue in sorted(t.issue.unique()):
   for arm in sorted(set(names)-set(t[(t.family==f)&(t.issue==issue)].arm)):
    missing.append([study,f,issue,arm,'evaluation timeout' if arm=='D6' else 'reasoning quarantine'])
assert len(missing)==4
pd.DataFrame(missing,columns=keys+['reason']).to_csv(out/'missing.csv',index=False)
s=z.groupby(['study','family','arm']).agg(recorded=('issue','size'),known=('success','count'),solved=('success','sum'),success_known=('success','mean'),steps=('steps','mean'),tokens=('tokens','mean'),usd=('cost','mean'))
s['lower_solved']=s.solved
s['upper_solved']=s.solved+50-s.known
s.to_csv(out/'arms.csv')
g=pd.read_csv(out/'glm_length.csv').rename(columns={'instance_id':'issue','first_tokens':'first_input'}).assign(family='GLM')
l=pd.concat([g,x[x.study=='L0']]).pivot(index=['issue','family'],columns='arm',values='first_input')
print('First tokens matched', (l.D3r==l.L0).groupby(level='family').sum())
l.to_csv(out/'length_check.csv')
rng=np.random.default_rng(4705)
rows=[]
for (study,f),t in z.groupby(['study','family']):
 ref={'L0':'L0','V3':'C0','V4':'D0'}[study]
 for arm in sorted(set(t.arm)-{ref}):
  h=t[t.arm==arm].merge(t[t.arm==ref],on='issue',suffixes=('_a','_b'))
  h=h[h.provider_a==h.provider_b]
  for m in ['steps','tokens','cost','success']:
   v=h[[m+'_a',m+'_b']].dropna().to_numpy()
   def diff(w):
    u,b=w.mean(axis=-2).T
    return 100*(u-b) if m=='success' else 100*(u/b-1)
   lo,hi=np.percentile(diff(v[rng.integers(len(v),size=(10000,len(v)))]),[2.5,97.5])
   rows.append([study,f,arm,ref,m,len(v),*v.mean(axis=0),diff(v),lo,hi])
c=pd.DataFrame(rows,columns='study family arm ref metric pairs arm_mean ref_mean delta lo hi'.split())
c.to_csv(out/'paired.csv',index=False)
print(c[c.arm.isin(['D3r','D3'])].round(3).to_string(index=False))
for typ in ['reference','adapt']:
 p=pd.read_csv('router/results_'+typ+'/choices.csv')
 assert p.issue.nunique()==47 and p.groupby('issue').fold.nunique().max()==1
 q=p[(p.lam==2)&p.arm.isin(['D'+str(i) for i in range(9)])]
 v=q.merge(z[z.study=='V4'],on=['issue','family','arm'],how='left',validate='many_to_one')
 print(typ,len(v))
 for m in ['steps','tokens','success','cost']:
  assert np.allclose(v[m+'_x'],v[m+'_y']),m
assert (l.D3r==l.L0).all() and len(l)==150
import tarfile,json
recs=[]
with tarfile.open(out/'stageA_results_only.tar.gz') as tar:
 for member in tar:
  obj=json.load(tar.extractfile(member))
  recs.append([member.name.split('/')[-4],obj['instance_id'],obj['arm'],obj['success'],obj['steps'],obj['input_tokens']+obj['output_tokens'],obj['recorded_cost_usd']])
cols=['family','issue','arm','success','steps','tokens','cost']
def ordered(frame):
 return frame[cols].sort_values(cols[:3]).reset_index(drop=True)
pd.testing.assert_frame_equal(ordered(pd.DataFrame(recs,columns=cols)),ordered(x))
print('Verified 1196 records, 2546 runs and 2545 known outcomes.')
