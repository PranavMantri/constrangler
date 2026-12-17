"""V5-compatible issue-level sequential learning curves with cached embeddings.
Full: k=3,5; 20/40/60/80/100%; 3 subsampling seeds; inner dev, original 3 model seeds.
Pilot: k=3; 20/60/100%; one subsampling seed; GBM and GRU only.
The full mode is intentionally separate from the pilot, which is exploratory.
"""
import argparse,pathlib,sys,os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('v5',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('--pilot',action='store_true');args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
a=args.v5/'analysis';q=a/'sequential_predictor';sys.argv=['train_sequential.py',str(q/'turn_index.csv'),str(q/'turn_embeddings.npz'),str(a/'v3_audit/outcomes.csv'),str(a/'v4_audit/outcomes.csv'),str(a/'neural_router/fold_assignments.csv'),str(args.out)]
# Load the frozen V5 model definitions without executing its full main loop.
code=(q/'train_sequential.py').read_text();marker='rows, meta = [], []';assert code.count(marker)==1;ns={'__name__':'curve_reuse'};exec(compile(code.split(marker)[0],str(q/'train_sequential.py'),'exec'),ns)
methods=['behavior_gbm','gru_text'] if args.pilot else ['context_means','behavior_linear','behavior_gbm','mlp_mean_text','gru_text'];specs=dict(ns['METHODS']);fractions=[.2,.6,1.] if args.pilot else [.2,.4,.6,.8,1.];seeds=[17] if args.pilot else [17,43,71];landmarks=[3] if args.pilot else [3,5]
rows=[];assignment=[]
for k in landmarks:
 D=ns['landmark_data'](k);r=D[0]
 for fold in range(5):
  te=np.flatnonzero(r.fold.eq(fold));inner=(fold+1)%5
  for seed in seeds:
   rng=np.random.default_rng(seed+1000*fold);pool=r.loc[r.fold.ne(fold),['study','fold','instance_id']].drop_duplicates();nested={}
   for group,v in pool.groupby(['study','fold']):nested[group]=rng.permutation(sorted(v.instance_id))
   for fraction in fractions:
    ids=np.concatenate([v[:max(1,int(np.ceil(len(v)*fraction)))] for v in nested.values()]);tr=np.flatnonzero(r.instance_id.isin(ids));itr=tr[r.fold.iloc[tr].ne(inner)];idev=tr[r.fold.iloc[tr].eq(inner)];assert not set(r.instance_id.iloc[tr])&set(r.instance_id.iloc[te]);assert len(idev) and len(itr)
    for iid in sorted(set(ids)):assignment.append(dict(landmark=k,fold=fold,subsample_seed=seed,fraction=fraction,instance_id=iid))
    for name in methods:
     spec=specs[name];ep=None
     if spec[0]=='means':
      try:P=ns['means'](D,tr,te)
      except KeyError:
       # Tiny subsets can lack a context/arm group: use the training-only overall mean fallback.
       h=r.iloc[tr];look={x:((v.loc[v.known,'y'].sum()+1)/(v.known.sum()+2),np.log1p(v.rem_turns).mean(),np.log1p(v.rem_tokens/1e5).mean()) for x,v in h.groupby(['run','arm'])};fallback=((h.loc[h.known,'y'].sum()+1)/(h.known.sum()+2),np.log1p(h.rem_turns).mean(),np.log1p(h.rem_tokens/1e5).mean());P=np.array([look.get((x,y),fallback) for x,y in zip(r.run.iloc[te],r.arm.iloc[te])])
     elif spec[0]=='tab':P=ns['tabular'](D,tr,te,*spec[1:])
     else:
      _,dl,_=ns['fit_neural'](D,itr,idev,idev,*spec[1:]);ep=min(ns['EPOCH_GRID'],key=lambda e:(dl[e],e));P,_,_=ns['fit_neural'](D,tr,te,None,*spec[1:],epochs=ep)
     o=r.iloc[te][['study','run','instance_id','arm','fold','known','y','rem_turns','rem_tokens']].copy();o['landmark']=k;o['method']=name;o['fraction']=fraction;o['subsample_seed']=seed;o['n_train_issues']=len(ids);o['selected_epoch']=ep;o['p']=P[:,0];o['pred_rem_turns']=np.expm1(P[:,1]).clip(0,50-k);o['pred_rem_tokens']=(np.expm1(P[:,2])*1e5).clip(0);rows.append(o)
    print(k,fold,seed,fraction,'done',flush=True)
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
pred=pd.concat(rows,ignore_index=True);tag='pilot' if args.pilot else 'full';pred.to_csv(args.out/f'learning_{tag}_predictions.csv',index=False);pd.DataFrame(assignment).to_csv(args.out/f'learning_{tag}_subsets.csv',index=False)
def metric(g):
 h=g[g.known];return pd.Series(dict(n=len(g),auroc=roc_auc_score(h.y,h.p),auprc=average_precision_score(h.y,h.p),brier=brier_score_loss(h.y,h.p),mae_turns=(g.pred_rem_turns-g.rem_turns).abs().mean(),mae_tokens=(g.pred_rem_tokens-g.rem_tokens).abs().mean()))
met=pred.groupby(['landmark','fraction','subsample_seed','method']).apply(metric,include_groups=False).reset_index();met.to_csv(args.out/f'learning_{tag}_metrics.csv',index=False);print(met.to_string(index=False))
