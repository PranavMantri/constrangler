"""Strict out-of-fold audit + paired issue bootstrap for completed phases."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,mean_absolute_error
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--out',type=Path,default=Path('results'));p.add_argument('--primary-only',action='store_true');p.add_argument('--draws',type=int,default=1000);a=p.parse_args();O=a.out
methods=['context_means','behavior_linear','behavior_gbm','gru_scalar','gru_text']+([] if a.primary_only else ['linear_text','mlp_mean_text','mlp_last_text','gru_text_shuffled']);keys=['run','instance_id','arm'];runs=pd.read_csv(a.data/'runs.csv');allp=[];meta=[]
for k in [1,3,5,10]:
 for fold in range(5):
  expected=runs[(runs.steps>k)&(runs.fold==fold)].set_index(keys)
  for m in methods:
   path=O/f'k{k}_f{fold}_{m}.csv';h=pd.read_csv(path);j=json.loads(path.with_suffix('.json').read_text());assert not j['smoke'] and not j['historical_only'] and j['seeds']==[17,43,71];assert len(h)==len(expected) and not h.duplicated(keys).any();h=h.set_index(keys);assert set(h.index)==set(expected.index);e=expected.loc[h.index];assert np.array_equal(e.known,h.known) and np.array_equal(e.y,h.y);assert np.array_equal(e.steps-k,h.rem_turns);assert h.p.between(0,1).all() and h.fold.eq(fold).all();assert h.pred_rem_turns.between(0,50-k).all() and h.pred_rem_tokens.ge(0).all();allp.append(h.reset_index());meta.append(j)
d=pd.concat(allp,ignore_index=True);d.to_csv(O/'predictions.csv.gz',index=False,compression='gzip');pd.DataFrame(meta).to_json(O/'training.jsonl',orient='records',lines=True)
def metrics(h):
 q=h[h.known];return dict(n=len(h),known=len(q),issues=h.instance_id.nunique(),auroc=roc_auc_score(q.y,q.p),auprc=average_precision_score(q.y,q.p),brier=brier_score_loss(q.y,q.p),mae_turns=mean_absolute_error(h.rem_turns,h.pred_rem_turns),mae_tokens=mean_absolute_error(h.rem_tokens,h.pred_rem_tokens),mae_turns_raw=mean_absolute_error(h.rem_turns,h.raw_turns),mae_tokens_raw=mean_absolute_error(h.rem_tokens,h.raw_tokens))
rows=[]
for scope,h in [('all',d),*list(d.groupby('family'))]:
 for (k,m),g in h.groupby(['landmark','method']):rows.append(dict(scope=scope,landmark=k,method=m,**metrics(g)))
pd.DataFrame(rows).to_csv(O/'metrics.csv',index=False);print(pd.DataFrame(rows).query('scope=="all"').round(4).to_string(index=False),flush=True)
rng=np.random.default_rng(4705);cs=[]
for scope,h in [('all',d),*list(d.groupby('family'))]:
 for k,g in h.groupby('landmark'):
  base=g[g.method=='gru_text'].set_index(keys)
  for m in methods:
   if m=='gru_text':continue
   ref=g[g.method==m].set_index(keys);j=base.join(ref,lsuffix='_a',rsuffix='_b',validate='one_to_one').reset_index();assert len(j)==len(base)==len(ref)
   for metric,known,fn in [('auroc',True,lambda x:roc_auc_score(x.y_a,x.p_a)-roc_auc_score(x.y_a,x.p_b)),('brier',True,lambda x:np.mean((x.y_a-x.p_a)**2-(x.y_a-x.p_b)**2)),('mae_turns',False,lambda x:np.mean(abs(x.rem_turns_a-x.pred_rem_turns_a)-abs(x.rem_turns_a-x.pred_rem_turns_b))),('mae_tokens',False,lambda x:np.mean(abs(x.rem_tokens_a-x.pred_rem_tokens_a)-abs(x.rem_tokens_a-x.pred_rem_tokens_b)))]:
    q=j[j.known_a].reset_index(drop=True) if known else j;groups=list(q.groupby('instance_id').indices.values());v=[]
    for _ in range(a.draws):
     x=q.iloc[np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])]
     if metric=='auroc' and x.y_a.nunique()<2:continue
     v.append(fn(x))
    lo,hi=np.quantile(v,[.025,.975]);cs.append(dict(scope=scope,landmark=k,method='gru_text',reference=m,metric=metric,delta=fn(q),lo=lo,hi=hi,issues=len(groups),draws=len(v)))
  print('bootstrap',scope,k,flush=True)
pd.DataFrame(cs).to_csv(O/'paired_contrasts.csv',index=False);print('AUDIT PASSED',len(d),'out-of-fold predictions',flush=True)
