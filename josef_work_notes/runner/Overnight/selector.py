from pathlib import Path
import sys,os
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import brier_score_loss
root=Path('v5/analysis/neural_router')
sys.path.insert(0,str(root.resolve()))
import train_router as t,epoch_diagnostic as ep
t.torch.set_num_threads(1)
ep.SEEDS=(17,43,71)
out=Path('out/selector');out.mkdir(parents=True,exist_ok=True)
d=t.load(root)
for fold in range(5):
 te=d[d.fold==fold]
 for seed in [17,43,71]:
  rng=np.random.default_rng(seed+1000*fold)
  blocks=[rng.permutation(sorted(h.instance_id.unique())) for _,h in d[d.fold!=fold].groupby(['study','fold'])]
  for frac in ([1,.2,.4,.6,.8] if seed==17 else [.2,.4,.6,.8]):
   p=out/f'{fold}_{seed}_{frac}.csv'
   if p.exists():continue
   ids=np.concatenate([b[:int(np.ceil(frac*len(b)))] for b in blocks])
   tr=d[d.instance_id.isin(ids)]
   assert set(ids).isdisjoint(te.instance_id)
   sub=tr[tr.fold!=(fold+1)%5];dev=tr[tr.fold==(fold+1)%5]
   x,u,z,v=t.matrices(tr,te);X=np.c_[x,z];U=np.c_[u,v]
   k=tr.known.to_numpy();R=t.resources(tr)
   lr=LogisticRegression(C=.2,max_iter=1000).fit(X[k],tr.y.to_numpy()[k])
   reg=Ridge(alpha=20).fit(X,R)
   def avg(h):return [(h[h.known].y.sum()+1)/(h.known.sum()+2),h.tokens.mean(),h.usd.mean()]
   lookup={key:avg(h) for key,h in tr.groupby(['context','arm'])}
   prior=avg(tr)
   pred={'empirical':np.array([lookup.get(key,prior) for key in zip(te.context,te.arm)]),'linear':np.c_[lr.predict_proba(U)[:,1],t.inverse(reg.predict(U),reg.predict(X),R)]}
   best={};train={}
   for m in ['neural_context','neural_multitask']:
    val=ep.fit(sub,dev,m,ep.EPOCHS)
    e=min(val,key=lambda e:brier_score_loss(dev[dev.known].y,val[e][0][dev.known.values,0]))
    best[m]=e
    pred[m],probs=ep.fit(tr,te,m,[e])[e]
    train[m]=brier_score_loss(tr[tr.known].y,probs[k])
   frames=[]
   for m,y in pred.items():
    h=te.drop(columns=['text']).copy()
    h[['p','pred_tokens','pred_usd']]=y
    frames.append(h.assign(method=m,epoch=best.get(m),train_brier=train.get(m),fraction=frac,seed=seed,n_train=len(ids)))
   pd.concat(frames).to_csv(p.with_suffix('.tmp'),index=False)
   p.with_suffix('.tmp').replace(p)
   print('selector',p,flush=True)
   if '--smoke' in sys.argv:sys.exit()
rows=[];metrics=[]
for seed in [17,43,71]:
 for frac in [.2,.4,.6,.8,1]:
  pred=pd.concat([pd.read_csv(out/f'{k}_{17 if frac==1 else seed}_{frac}.csv') for k in range(5)],ignore_index=True)
  rows.append(t.policy(pred).assign(fraction=frac,seed=seed))
  metrics.append(t.metrics(pred).assign(fraction=frac,seed=seed))
pd.concat(rows).to_csv('out/selector_choices.csv',index=False)
pd.concat(metrics).to_csv('out/selector_metrics.csv',index=False)
