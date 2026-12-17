"""Paired cluster-bootstrap intervals for exploratory TF-IDF contrasts, fixed OOF predictions."""
import sys,pathlib,numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
out=pathlib.Path(sys.argv[1]);d=pd.read_csv(out/'modality_linear_predictions.csv'); key=['study','run','instance_id','arm','y'];rng=np.random.default_rng(4705); rows=[]
comparisons=[('behavior_notes','behavior'),('behavior_full','behavior_commands_observations'),('full_text','commands_observations')]
def auc(y,p):
 n1=y.sum();n0=len(y)-n1;return (rankdata(p)[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
for k,g in d[d.known].groupby('landmark'):
 w=g.pivot(index=key,columns='method',values='p').reset_index(); groups=[np.flatnonzero(w.instance_id.eq(i)) for i in w.instance_id.unique()];y=w.y.to_numpy();ds=[np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]) for _ in range(2000)];ds=[ix for ix in ds if len(np.unique(y[ix]))==2]
 for a,b in comparisons:
  x=w[a].to_numpy();z=w[b].to_numpy();delta=auc(y,x)-auc(y,z);v=[auc(y[ix],x[ix])-auc(y[ix],z[ix]) for ix in ds];lo,hi=np.quantile(v,[.025,.975]);rows.append(dict(landmark=k,a=a,b=b,metric='auroc',delta=delta,lo=lo,hi=hi,draws=len(v),issues=len(groups)))
pd.DataFrame(rows).to_csv(out/'modality_linear_auroc_contrasts.csv',index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
