"""Same spaCy RoBERTa checkpoint, exact final-block replay, grouped offline routing."""
import train as T
import argparse,copy,hashlib,importlib.metadata,json,os,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss,roc_auc_score
ROOT=Path(__file__).resolve().parent
METHODS=['frozen','last_block','lora_last_block']; EPOCHS=[4,10,20]
SEEDS=[17,43,71]; RANK=4

def tensor(out):
 if torch.is_tensor(out): return out
 if isinstance(out,tuple) and torch.is_tensor(out[0]):return out[0]
 raise TypeError(f'Unsupported layer output: {type(out)}')

def extract(issues,ids):
 import spacy
 from thinc.types import Ragged
 assert importlib.metadata.version('en-core-web-trf')=='3.8.0'
 nlp=spacy.load('en_core_web_trf',exclude=['tagger','parser','attribute_ruler','lemmatizer','ner'])
 pipe=nlp.get_pipe('transformer');pipe.all_layer_outputs=False;model=pipe.model
 ref=model.get_ref('transformer');ref.attrs['_all_layer_outputs']=False
 root=ref.shims[0]._model
 candidates=[(n,m) for n,m in root.named_modules() if isinstance(m,nn.ModuleList) and len(m)==12 and 5_000_000<sum(p.numel() for p in m[-1].parameters())<10_000_000]
 assert len(candidates)==1,[(n,len(m)) for n,m in root.named_modules() if isinstance(m,nn.ModuleList)]
 name,layers=candidates[0];block=layers[-1];root.requires_grad_(False);root.eval()
 # Thinc begin_update toggles train mode. Disable dropout for deterministic cache/probe.
 for m in root.modules():
  if isinstance(m,nn.Dropout):m.p=0.
 # If a version uses functional dropout, parity below must still pass.
 original=copy.deepcopy(block).cpu().eval();cache={};maxerr=0.
 for i in ids:
  doc=nlp.make_doc(issues[i]['text']);assert len(doc)
  captured=[]
  def record(mod,args,kwargs,out):
   captured.append((args,kwargs,tensor(out).detach()))
  h=block.register_forward_hook(record,with_kwargs=True)
  try:
   base=pipe.predict([doc]).last_hidden_layer_states[0].dataXd.mean(0).copy()
  finally:
   h.remove()

  assert captured
  shapes=[tuple(x.shape) for _,_,x in captured]
  sizes=[a*b for a,b,c in shapes]
  assert all(c==768 for a,b,c in shapes)
  total=sum(sizes)
  weights=np.zeros(total,dtype=np.float32)

  for lo in range(0,total,768):
   hi=min(total,lo+768)
   cursor=[0,0]

   def probe(mod,args,kwargs,out):
    x=tensor(out)
    j,offset=cursor
    assert tuple(x.shape)==shapes[j]
    n=sizes[j]
    z=torch.zeros(x.shape,dtype=x.dtype,device=x.device)
    a=max(offset,lo)
    b=min(offset+n,hi)
    if a<b:
     k=torch.arange(a,b,device=x.device)
     z.reshape(-1,768)[k-offset,k-lo]=1
    cursor[:]=[j+1,offset+n]
    return z if torch.is_tensor(out) else (z,*out[1:])

   h=block.register_forward_hook(probe,with_kwargs=True)
   try:
    v=pipe.predict([doc]).last_hidden_layer_states[0].dataXd.mean(0)
   finally:
    h.remove()
   assert cursor==[len(captured),total]
   weights[lo:hi]=v[:hi-lo]

  assert np.isfinite(weights).all()
  assert weights.min()>=-1e-7

  def clone(x):
   if torch.is_tensor(x):
    return x.detach().clone()
   if isinstance(x,tuple):
    return tuple(clone(v) for v in x)
   if isinstance(x,list):
    return [clone(v) for v in x]
   if isinstance(x,dict):
    return {k:clone(v) for k,v in x.items()}
   return x

  saved=[]
  offset=0
  for (args,kwargs,x),n in zip(captured,sizes):
   w=torch.from_numpy(weights[offset:offset+n].copy()).reshape(x.shape[:2])
   saved.append((clone(args),clone(kwargs),w))
   offset+=n

  with torch.no_grad():
   replayed=pool(original,saved).numpy()
  err=float(np.max(np.abs(base-replayed)))
  maxerr=max(maxerr,err)
  print("FORWARD PARITY",i,err,flush=True)
  assert np.allclose(base,replayed,rtol=2e-3,atol=2e-4),(i,err)
  cache[i]=saved
  print('CACHE',len(cache),'/',len(ids),'max_error',maxerr,flush=True)
 # Cache is label-free; original block is reset independently for every fit.
 meta={'package':'en-core-web-trf=3.8.0','layer':name+'.11','max_pooling_abs_error':maxerr,'checkpoint_sha256':hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in original.parameters())).hexdigest()}
 return original,cache,meta

def pool(block,items):
 return torch.stack([(tensor(block(*args,**kwargs))*w.unsqueeze(-1)).sum((0,1)) for args,kwargs,w in items]).sum(0)

class LoRA(nn.Module):
 def __init__(self,base,rank=RANK):
  super().__init__();self.base=base.requires_grad_(False);self.a=nn.Linear(base.in_features,rank,bias=False);self.b=nn.Linear(rank,base.out_features,bias=False);nn.init.zeros_(self.b.weight);self.scale=2.
 def forward(self,x):return self.base(x)+self.scale*self.b(self.a(x))

def make_block(original,method):
 b=copy.deepcopy(original);b.requires_grad_(False)
 if method=='last_block':b.requires_grad_(True)
 elif method=='lora_last_block':
  # LoRA on all final-block linear projections (attention and feedforward), not all 12 blocks.
  paths=[n for n,m in b.named_modules() if isinstance(m,nn.Linear)]
  assert len(paths)>=4,paths
  for name in paths:
   parent,_,child=name.rpartition('.');m=b.get_submodule(parent) if parent else b;setattr(m,child,LoRA(getattr(m,child)))
 elif method!='frozen':raise ValueError(method)
 return b

def arrays(d,issues,repos):
 m=np.eye(3)[[T.MODELS.index(i) for i in d.family]];ai=[T.ARMS.index(i) for i in d.arm];s=np.eye(9)[ai]
 c=np.c_[m,s,T.DESC[ai],(m[:,:,None]*s[:,None,:]).reshape(len(d),27)]
 meta=np.array([[np.log1p(len(issues[i]['text']))/10,*[issues[i]['repo']==r for r in repos]] for i in d.issue]);return torch.tensor(c,dtype=torch.float32),torch.tensor(meta,dtype=torch.float32)

def fit(a,b,issues,original,cache,method,seed,epochs):
 assert not set(a.issue)&set(b.issue)
 torch.manual_seed(seed);rng=np.random.default_rng(seed)
 a=a.reset_index(drop=True);b=b.reset_index(drop=True);repos=sorted({issues[i]['repo'] for i in a.issue});c,z=arrays(a,issues,repos);ct,zt=arrays(b,issues,repos)
 block=make_block(original,method);block.eval();head=T.Router(c.shape[1],768+z.shape[1]);params=[p for p in block.parameters() if p.requires_grad]
 opt=torch.optim.AdamW([{'params':head.parameters(),'lr':.003},{'params':params,'lr':2e-5 if method=='last_block' else 3e-4}],weight_decay=.02)
 ids=sorted(a.issue.unique());vids=sorted(b.issue.unique());groups={i:np.flatnonzero(a.issue==i) for i in ids};vgroups={i:np.flatnonzero(b.issue==i) for i in vids}
 with torch.no_grad():frozen={i:pool(original,cache[i]) for i in ids+vids}
 # Normalize with training-only feature moments; keep identical normalization across variants.
 zz=torch.stack([frozen[i] for i in ids]);mean=zz.mean(0);sd=zz.std(0).clamp_min(.1)
 raw=np.log1p(a[T.RES].to_numpy()/T.SCALE);sc=StandardScaler().fit(raw);r=torch.tensor(sc.transform(raw),dtype=torch.float32);y=torch.tensor(a.success.to_numpy(),dtype=torch.float32)
 def forward(i,ix,context,meta):
  e=frozen[i] if method=='frozen' else pool(block,cache[i]);e=((e-mean)/sd).clamp(-8,8);return head(context[ix],torch.cat([e.expand(len(ix),-1),meta[ix]],1))
 def pred(ii,gg,cc,mm):
  h=torch.empty((len(cc),4));head.eval()
  with torch.no_grad():
   for i in ii:ix=gg[i];h[ix]=forward(i,ix,cc,mm)
  return h.numpy()
 out={};start=time.monotonic();changed=False
 for ep in range(1,max(epochs)+1):
  head.train();block.eval()
  for batch in np.array_split(rng.permutation(ids),int(np.ceil(len(ids)/4))):
   opt.zero_grad();loss=0.
   for i in batch:
    ix=groups[i];h=forward(i,ix,c,z);loss=loss+(nn.functional.binary_cross_entropy_with_logits(h[:,0],y[ix])+.25*nn.functional.mse_loss(h[:,1:],r[ix]))/len(batch)
   assert torch.isfinite(loss);loss.backward()
   if params:
    assert any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in params),'encoder receives no gradient'
   torch.nn.utils.clip_grad_norm_([*head.parameters(),*params],1.);opt.step()
  if ep in epochs:
   h=pred(vids,vgroups,ct,zt);tr=pred(ids,groups,c,z);p=1/(1+np.exp(-np.clip(h[:,0],-30,30)));res=T.resources(raw,sc.inverse_transform(tr[:,1:]),sc.inverse_transform(h[:,1:]));assert np.isfinite(res).all();out[ep]=(p,res)
 if params:
  with torch.no_grad():
   changed=not torch.allclose(pool(block,cache[ids[0]]),frozen[ids[0]],rtol=1e-5,atol=1e-6)
  assert changed,'encoder output did not change'
 print('FIT',method,seed,max(epochs),'trainable_encoder',sum(p.numel() for p in params),'changed',changed,'seconds',round(time.monotonic()-start,1),flush=True)
 return out

def fit_fold(a,b,issues,original,cache,method):
 ids=np.array(sorted(a.issue.unique()));scores={e:[] for e in EPOCHS}
 # 3 inner issue-grouped folds, one seed for epoch selection only.
 for tr,va in KFold(3,shuffle=True,random_state=884).split(ids):
  x=a[a.issue.isin(ids[tr])];v=a[a.issue.isin(ids[va])]
  for ep,(p,r) in fit(x,v,issues,original,cache,method,SEEDS[0],EPOCHS).items():scores[ep].append(brier_score_loss(v.success,p)+.1*np.abs(np.log1p(r/T.SCALE)-np.log1p(v[T.RES].to_numpy()/T.SCALE)).mean())
 e=min(EPOCHS,key=lambda k:np.mean(scores[k]));preds=[fit(a,b,issues,original,cache,method,s,[e])[e] for s in SEEDS];return np.mean([x[0] for x in preds],0),np.mean([x[1] for x in preds],0),e

def atomic_csv(df,p):
 tmp=p.with_suffix('.tmp');df.to_csv(tmp,index=False);tmp.replace(p)

def evaluate(d,issues,original,cache,out,signature):
 ids=np.array(sorted(d.issue.unique()));pred=[];choices=[]
 for f,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=4705).split(ids)):
  a=d[d.issue.isin(ids[tr])];b=d[d.issue.isin(ids[te])];hs={}
  for method in METHODS:
   dest=out/f'fold{f}_{method}.csv'
   if dest.exists():
    h=pd.read_csv(dest);assert len(h)==len(b) and h[T.KEY].equals(b[T.KEY].reset_index(drop=True)) and h.signature.eq(signature).all()
   else:
    p,r,e=fit_fold(a,b,issues,original,cache,method);h=b.copy();h['p']=p;h[['pred_'+k for k in T.RES]]=r;h['fold']=f;h['method']=method;h['epochs']=e;h['signature']=signature;atomic_csv(h,dest)
   hs[method]=h;pred.append(h)
  for lam in T.LAM:
   u=a.success-lam*a.cost;glob=u.groupby(a.arm).mean().idxmax();best=u.groupby([a.family,a.arm]).mean().groupby(level=0).idxmax().map(lambda x:x[1]).to_dict()
   for (i,m),g in b.groupby(['issue','family']):
    u=g.success-lam*g.cost;pol={'D0':g[g.arm=='D0'].iloc[0],'D3':g[g.arm=='D3'].iloc[0],'global_static':g[g.arm==glob].iloc[0],'model_static':g[g.arm==best[m]].iloc[0],'oracle':g.loc[u.idxmax()]}
    for method,h in hs.items():
     h=h[(h.issue==i)&(h.family==m)];pol[method]=h.loc[(h.p-lam*h.pred_cost).idxmax()]
    for method,r in pol.items():choices.append(dict(issue=i,family=m,fold=f,method=method,lam=lam,arm=r.arm,success=r.success,steps=r.steps,tokens=r.tokens,cost=r.cost,utility=r.success-lam*r.cost))
    choices.append(dict(issue=i,family=m,fold=f,method='random_expected',lam=lam,arm='uniform',success=g.success.mean(),steps=g.steps.mean(),tokens=g.tokens.mean(),cost=g.cost.mean(),utility=u.mean()))
  print('FOLD DONE',f,flush=True)
 P=pd.concat(pred);Q=pd.DataFrame(choices);assert P.groupby('issue').fold.nunique().max()==1;assert not P.duplicated(T.KEY+['method']).any();assert Q.groupby(['method','lam']).size().eq(len(ids)*3).all()
 atomic_csv(P,out/'predictions.csv');atomic_csv(Q,out/'choices.csv');s=[];contr=[];met=[];rng=np.random.default_rng(4705)
 for scope,p,q in [('all',P,Q),*((m,P[P.family==m],Q[Q.family==m]) for m in T.MODELS)]:
  for method,g in p.groupby('method'):met.append(dict(scope=scope,method=method,auroc=roc_auc_score(g.success,g.p),brier=brier_score_loss(g.success,g.p),**{k+'_mae':np.abs(g[k]-g['pred_'+k]).mean() for k in T.RES}))
  for lam,gg in q.groupby('lam'):
   for method,g in gg.groupby('method'):
    s.append(dict(scope=scope,lam=lam,method=method,n=len(g),**g[['success',*T.RES,'utility']].mean().to_dict()))
    for baseline in ['frozen','model_static','D3','random_expected']:
     x=(g.set_index(['issue','family']).utility-gg[gg.method==baseline].set_index(['issue','family']).utility).groupby(level=0).mean().to_numpy();lo,hi=np.quantile(x[rng.integers(len(x),size=(10000,len(x)))].mean(1),[.025,.975]);contr.append(dict(scope=scope,lam=lam,method=method,baseline=baseline,delta=x.mean(),lo=lo,hi=hi))
 atomic_csv(pd.DataFrame(s),out/'policy.csv');atomic_csv(pd.DataFrame(contr),out/'contrasts.csv');atomic_csv(pd.DataFrame(met),out/'metrics.csv');print(pd.DataFrame(s).query('scope=="all" and lam==2').to_string(index=False));(out/'COMPLETE').write_text(signature+'\n')

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'results_adapt');p.add_argument('--threads',type=int,default=4);p.add_argument('--smoke',action='store_true');p.add_argument('--allow-partial',action='store_true');a=p.parse_args();torch.set_num_threads(a.threads)
 d,issues,audit=T.load(a.archive);assert (audit['total_v4']==1350 and audit['complete_issues']==49) or (a.allow_partial and audit['complete_issues']>=15),audit
 ids=sorted(d.issue.unique());out=a.out;out.mkdir(parents=True,exist_ok=True)
 if a.smoke:ids=ids[:4]
 original,cache,meta=extract(issues,ids)
 if a.smoke:
  for method in METHODS:fit(d[d.issue.isin(ids[:3])],d[d.issue.isin(ids[3:])],issues,original,cache,method,17,[1])
  print('NATIVE SMOKE PASSED');return
 with torch.no_grad():vectors=np.stack([pool(original,cache[i]).numpy() for i in ids])
 np.savez_compressed(out/'issue_embeddings.npz',issue=np.array(ids),embedding=vectors)
 signature=hashlib.sha256(d.to_csv(index=False).encode()+json.dumps(meta,sort_keys=True).encode()+Path(__file__).read_bytes()+Path(T.__file__).read_bytes()).hexdigest();(out/'audit.json').write_text(json.dumps({**audit,**meta,'signature':signature,'methods':METHODS,'epochs':EPOCHS,'seeds':SEEDS,'lambda_grid':T.LAM},indent=2));evaluate(d,issues,original,cache,out,signature)
if __name__=='__main__':main()
