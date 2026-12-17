"""Static multitask router, issue-grouped nested CV. No paid inference."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse,json,re,tarfile
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD,PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score,brier_score_loss,mean_absolute_error
ROOT=Path(__file__).resolve().parent
KEY=['issue','family','arm']; RES=['steps','tokens','cost']; MODELS=['GLM','DeepSeek','Gemma']; ARMS=['D'+str(i) for i in range(9)]
# semantic, required labels/keys, order, hierarchy, JSON, closed fields, granularity
DESC=np.array([[0,0,0,0,0,0,0],[1,1,0,0,0,0,1],[1,1,1,0,0,0,1],[1,0,0,0,0,0,1],[1,1,0,1,0,0,1],[1,1,0,0,1,0,1],[1,1,0,0,0,1,1],[1,1,0,0,0,0,.6],[1,0,1,0,0,0,1]])
LAM=[0,2,5,10]; SEEDS=[17,43,71]; EPOCHS=[15,40,80]; SCALE=np.array([1,1,.01])
def load(archive):
 d=pd.read_csv(ROOT/'data/v4_cells.csv');issues=json.loads((ROOT/'data/issues.json').read_text());old=d.set_index(KEY);extra=[];seen=set()
 if archive:
  with tarfile.open(archive,'r:*') as t:
   for m in t:
    q=re.fullmatch(r'(?:\./)?state/runs/core/(DeepSeek|Gemma)/([^/]+)/(D[0-8])/result\.json',m.name)
    if not q or not m.isfile():continue
    family,issue,arm=q.groups();key=(issue,family,arm);assert key not in seen;seen.add(key);r=json.load(t.extractfile(m));assert r['instance_id']==issue and r['arm']==arm and issue in issues and r['success'] in (0,1) and (not r['success'] or r['official'])
    v=dict(issue=issue,family=family,arm=arm,success=int(r['success']),success_unknown=False,steps=r['steps'],tokens=r['input_tokens']+r['output_tokens'],cost=r['recorded_cost_usd'],stop=r['exit'])
    if key in old.index:assert all(np.isclose(old.loc[key,k],v[k]) for k in ['success',*RES]),(key,'historical drift')
    else:extra.append(v)
  assert set(k for k in old.index if k[1]!='GLM')<=seen,'missing historical cells'
  d=pd.concat([d,pd.DataFrame(extra)],ignore_index=True)
 assert not d.duplicated(KEY).any() and d[RES].ge(0).all().all()
 n=d[~d.success_unknown].groupby('issue').size();ids=sorted(n[n==27].index);audit=dict(total_v4=len(d),new_core_rows=len(extra),complete_issues=len(ids),excluded=sorted(set(d.issue)-set(ids)))
 print(audit,flush=True);return d[d.issue.isin(ids)].sort_values(KEY).reset_index(drop=True),issues,audit

def features(a,b,issues,emb):
 ids=sorted(a.issue.unique());ts=sorted(b.issue.unique());assert not set(ids)&set(ts)
 if emb is None:
  v=TfidfVectorizer(ngram_range=(1,2),max_features=4000,sublinear_tf=True);x=v.fit_transform([issues[i]['text'] for i in ids]);xt=v.transform([issues[i]['text'] for i in ts]);p=TruncatedSVD(min(16,len(ids)-1,x.shape[1]-1),random_state=4705);z=p.fit_transform(x);zt=p.transform(xt)
 else:
  p=PCA(min(16,len(ids)-1));z=p.fit_transform(np.stack([emb[i] for i in ids]));zt=p.transform(np.stack([emb[i] for i in ts]))
 sc=StandardScaler().fit(z);z=np.clip(sc.transform(z),-5,5);zt=np.clip(sc.transform(zt),-5,5);repos=sorted({issues[i]['repo'] for i in ids})
 def ex(d,ii,zz):
  m=np.eye(3)[[MODELS.index(i) for i in d.family]];ai=[ARMS.index(i) for i in d.arm];s=np.eye(9)[ai];c=np.c_[m,s,DESC[ai],(m[:,:,None]*s[:,None,:]).reshape(len(d),27)];lookup=dict(zip(ii,zz));text=np.stack([lookup[i] for i in d.issue]);meta=np.array([[np.log1p(len(issues[i]['text']))/10,*[issues[i]['repo']==r for r in repos]] for i in d.issue]);return c.astype('f'),np.c_[text,meta].astype('f')
 return (*ex(a,ids,z),*ex(b,ts,zt))
class Router(nn.Module):
 def __init__(self,c,z):
  super().__init__();self.context=nn.Sequential(nn.Linear(c,24),nn.GELU());self.text=nn.Sequential(nn.Linear(z,16),nn.GELU()) if z else None;self.body=nn.Sequential(nn.Linear(24+(16 if z else 0),32),nn.GELU(),nn.Dropout(.15),nn.Linear(32,16),nn.GELU(),nn.Linear(16,4))
 def forward(self,c,z):
  c=self.context(c);return self.body(torch.cat([c,self.text(z)],1) if self.text is not None else c)
def resources(y,p,t):
 # Arithmetic mean correction, fit on training residuals only.
 sm=np.exp(np.clip(y-p,-8,8)).mean(0);return np.maximum(0,(np.exp(np.clip(t,-8,16))*sm-1)*SCALE)
def neural(c,z,a,ct,zt,epochs,seed,check=False):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Router(c.shape[1],z.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02);y=torch.tensor(a.success.to_numpy(),dtype=torch.float32);raw=np.log1p(a[RES].to_numpy()/SCALE);sc=StandardScaler();r=torch.tensor(sc.fit_transform(raw),dtype=torch.float32);c,z,ct,zt=map(torch.from_numpy,(c,z,ct,zt));out={}
 for ep in range(1,epochs+1):
  net.train()
  for ix in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/128))):
   h=net(c[ix],z[ix]);loss=nn.functional.binary_cross_entropy_with_logits(h[:,0],y[ix])+.25*nn.functional.mse_loss(h[:,1:],r[ix]);opt.zero_grad();loss.backward();opt.step()
  if ep==epochs or check and ep in EPOCHS:
   net.eval()
   with torch.no_grad():h=net(ct,zt);p=h[:,0].sigmoid().numpy();tr=net(c,z)[:,1:].numpy();out[ep]=(p,resources(raw,sc.inverse_transform(tr),sc.inverse_transform(h[:,1:].numpy())))
 return out if check else out[epochs]
def linear(c,z,a,ct,zt):
 x=np.c_[c,z];xt=np.c_[ct,zt];lr=LogisticRegression(C=.2,max_iter=1000).fit(x,a.success);r=np.log1p(a[RES].to_numpy()/SCALE);reg=Ridge(alpha=20).fit(x,r);return lr.predict_proba(xt)[:,1],resources(r,reg.predict(x),reg.predict(xt))
def epoch(a,issues,emb,text):
 ids=np.array(sorted(a.issue.unique()));scores={e:[] for e in EPOCHS}
 for tr,va in KFold(3,shuffle=True,random_state=884).split(ids):
  x=a[a.issue.isin(ids[tr])];v=a[a.issue.isin(ids[va])];c,z,ct,zt=features(x,v,issues,emb)
  if not text:z=z[:,:0];zt=zt[:,:0]
  for e,(p,r) in neural(c,z,x,ct,zt,max(EPOCHS),17,True).items():scores[e].append(brier_score_loss(v.success,p)+.1*np.abs(np.log1p(r/SCALE)-np.log1p(v[RES].to_numpy()/SCALE)).mean())
 return min(EPOCHS,key=lambda e:np.mean(scores[e]))
def evaluate(d,issues,emb,out):
 ids=np.array(sorted(d.issue.unique()));assert len(ids)>=15;preds=[];pol=[];epochs=[]
 for f,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=4705).split(ids)):
  a=d[d.issue.isin(ids[tr])];b=d[d.issue.isin(ids[te])];c,z,ct,zt=features(a,b,issues,emb);lookup={k:np.r_[(g.success.sum()+1)/(len(g)+2),g[RES].mean().values] for k,g in a.groupby(['family','arm'])};v=np.stack([lookup[k] for k in zip(b.family,b.arm)]);models={'empirical':(v[:,0],v[:,1:])}
  for name,text in [('context',False),('issue',True)]:
   zz=z if text else z[:,:0];tt=zt if text else zt[:,:0];models['linear_'+name]=linear(c,zz,a,ct,tt);e=epoch(a,issues,emb,text);epochs.append(dict(fold=f,method=name,epochs=e));p=[neural(c,zz,a,ct,tt,e,s) for s in SEEDS];models['mlp_'+name]=(np.mean([x[0] for x in p],0),np.mean([x[1] for x in p],0))
  hs={}
  for name,(p,r) in models.items():
   h=b.copy();h['fold']=f;h['method']=name;h['p']=p;h[['pred_'+k for k in RES]]=r;hs[name]=h;preds.append(h)
  for lam in LAM:
   u=a.success-lam*a.cost;glob=u.groupby(a.arm).mean().idxmax();best=u.groupby([a.family,a.arm]).mean().groupby(level=0).idxmax().map(lambda x:x[1]).to_dict()
   for (i,m),g in b.groupby(['issue','family']):
    assert len(g)==9;u=g.success-lam*g.cost;choices={'D0':g[g.arm=='D0'].iloc[0],'D3':g[g.arm=='D3'].iloc[0],'global_static':g[g.arm==glob].iloc[0],'model_static':g[g.arm==best[m]].iloc[0],'oracle':g.loc[u.idxmax()]}
    for name,h in hs.items():
     h=h[(h.issue==i)&(h.family==m)];choices[name]=h.loc[(h.p-lam*h.pred_cost).idxmax()]
    for name,r in choices.items():pol.append(dict(issue=i,family=m,fold=f,method=name,lam=lam,arm=r.arm,success=r.success,steps=r.steps,tokens=r.tokens,cost=r.cost,utility=r.success-lam*r.cost))
    pol.append(dict(issue=i,family=m,fold=f,method='random_expected',lam=lam,arm='uniform',success=g.success.mean(),steps=g.steps.mean(),tokens=g.tokens.mean(),cost=g.cost.mean(),utility=u.mean()))
  print('fold',f,'done',epochs[-2:],flush=True)
 P=pd.concat(preds);Q=pd.DataFrame(pol);P.to_csv(out/'predictions.csv',index=False);Q.to_csv(out/'choices.csv',index=False);pd.DataFrame(epochs).to_csv(out/'epochs.csv',index=False);assert P.groupby('issue').fold.nunique().max()==1 and Q.groupby(['method','lam']).size().eq(len(ids)*3).all()
 summaries=[];contrasts=[];metrics=[];rng=np.random.default_rng(4705)
 for scope,pp,qq in [('all',P,Q),*((m,P[P.family==m],Q[Q.family==m]) for m in MODELS)]:
  for n,g in pp.groupby('method'):metrics.append(dict(scope=scope,method=n,auroc=roc_auc_score(g.success,g.p),brier=brier_score_loss(g.success,g.p),**{k+'_mae':mean_absolute_error(g[k],g['pred_'+k]) for k in RES}))
  for lam,q in qq.groupby('lam'):
   for n,g in q.groupby('method'):
    summaries.append(dict(scope=scope,lam=lam,method=n,n=len(g),**g[['success',*RES,'utility']].mean().to_dict()))
    for baseline in ['model_static','D3','mlp_context','linear_issue']:
     delta=(g.set_index(['issue','family']).utility-q[q.method==baseline].set_index(['issue','family']).utility).groupby(level=0).mean().to_numpy();lo,hi=np.quantile(delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1),[.025,.975]);contrasts.append(dict(scope=scope,lam=lam,method=n,baseline=baseline,delta=delta.mean(),lo=lo,hi=hi))
 S=pd.DataFrame(summaries);S.to_csv(out/'policy.csv',index=False);pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False);pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);print(S.query('scope=="all" and lam==2').round(5).to_string(index=False))
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--embeddings',type=Path);p.add_argument('--out',type=Path,default=ROOT/'results_lexical');a=p.parse_args();torch.set_num_threads(1);d,issues,audit=load(a.archive);emb=None
 if a.embeddings:
  with np.load(a.embeddings,allow_pickle=False) as z:emb=dict(zip(z['issue'],z['embedding']));assert set(d.issue)<=set(emb) and all(v.shape==(768,) and np.isfinite(v).all() for v in emb.values())
 a.out.mkdir(parents=True,exist_ok=True);(a.out/'audit.json').write_text(json.dumps({**audit,'representation':'RoBERTa' if emb is not None else 'TF-IDF/SVD','lambda_grid':LAM,'seeds':SEEDS,'unit':'USD'},indent=2));evaluate(d,issues,emb,a.out)
if __name__=='__main__':main()
