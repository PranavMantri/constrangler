"""CPU. Frozen encoder, identical feature widths and inner validation across variants."""
from pathlib import Path
import os,sys,hashlib,subprocess,json
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
job=sys.argv[1]
smoke='--smoke' in sys.argv
out=Path('out')/('smoke' if smoke else job);out.mkdir(parents=True,exist_ok=True)
a=Path('v5/analysis');q=a/'sequential_predictor'
def embeddings():
 import spacy,torch,sqlite3,importlib.metadata
 torch.set_num_threads(1)
 assert importlib.metadata.version('en-core-web-trf')=='3.8.0'
 nlp=spacy.load('en_core_web_trf',exclude=['tagger','parser','attribute_ruler','lemmatizer','ner'])
 ns={'__name__':'extract'}
 old=sys.argv;sys.argv=['extract','v5','raw/Dec17',str(out)]
 exec(Path('s1/modality_linear.py').read_text().split('rows=[]')[0],ns)
 sys.argv=old
 t=ns['t'];db=sqlite3.connect(out/'embed.sqlite')
 db.execute('create table if not exists vectors(h primary key,x)')
 cfg='en_core_web_trf-3.8.0|last-mean|float32|32-spacy-tokens|'+spacy.__version__
 E={h:np.frombuffer(x,np.float32) for h,x in db.execute('select h,x from vectors')}
 index={}
 for col in ns['mods']:
  todo={}
  for v in t[col].fillna('').unique():
   text=nlp.make_doc(v)[:32].text.strip()
   h=hashlib.sha256((cfg+'|'+text).encode()).hexdigest()
   if not text:E[h]=np.zeros(768,np.float32)
   if h not in E:todo[h]=text
   index[col,v]=h
  for j,(h,doc) in enumerate(zip(todo,nlp.pipe(todo.values(),batch_size=12))):
   v=doc._.trf_data.last_hidden_layer_state.dataXd.mean(0).astype(np.float32)
   assert v.shape==(768,) and np.isfinite(v).all()
   E[h]=v;db.execute('insert into vectors values(?,?)',(h,v.tobytes()))
   if j%250==0:db.commit();print(col,j,len(todo),flush=True)
  db.commit()
 (out/'config.txt').write_text(cfg)
 by={}
 for key,g in t.groupby(['run','instance_id','arm']):
  by[key]=np.stack([[E[index[c,v]] for v in g[c].fillna('')] for c in ns['mods']])
 return by
by=embeddings() if job=='modal' and not smoke else None
sys.argv=['train',str(q/'turn_index.csv'),str(q/'turn_embeddings.npz'),str(a/'v3_audit/outcomes.csv'),str(a/'v4_audit/outcomes.csv'),str(a/'neural_router/fold_assignments.csv'),str(out)]
ns={'__name__':'reuse'}
exec((q/'train_sequential.py').read_text().split('rows, meta = [], []')[0],ns)
if smoke:ns.update(SEEDS=(17,),EPOCH_GRID=(1,))
mods={'context':(0,[]),'behavior':(1,[]),'notes':(0,[0]),'commands':(0,[1]),'observations':(0,[2]),'commands_observations':(0,[1,2]),'full_text':(0,[0,1,2]),'behavior_notes':(1,[0]),'behavior_commands_observations':(1,[1,2]),'behavior_full':(1,[0,1,2])}
for k in ([3,5,1,10] if job=='modal' else [3,5]):
 D=ns['landmark_data'](k);r,X,S,B,perm=D
 if job=='modal':
  Z=np.stack([by[tuple(x)][:,:k] for x in r[ns['key']].to_numpy()]) if by else np.repeat(X[:,None],3,axis=1)
  assert Z.shape==(len(r),3,k,768)
  tasks=[(name,mode) for mode in ['mean','gru'] for name in mods]
 else:tasks=[(x,'transfer') for x in ['DeepSeek','Gemma','GLM','V3toV4','repositories']]
 for name,mode in tasks:
  p=out/f'{k}_{mode}_{name}.csv'
  if p.exists():continue
  rows=[]
  if job=='modal':
   b,cols=mods[name]
   A=(r,Z[:,cols].mean(1) if cols else np.zeros_like(X),S if b else np.zeros_like(S),B,perm)
   folds=r.fold.to_numpy()
  else:
   A=D
   fam=r.run.str.split('_').str[0].str.lower()
   folds=r.fold.to_numpy()
   if name=='repositories':
    from sklearn.model_selection import GroupKFold
    folds=np.zeros(len(r),int)
    for j,(_,idx) in enumerate(GroupKFold(5).split(r,groups=r.instance_id.str.split('__').str[0])):folds[idx]=j
  for fold in range(5):
   tr=folds!=fold;te=~tr
   if job!='modal' and name!='repositories':
    target=(r.study.eq('V4') if name=='V3toV4' else fam.eq(name.lower())).to_numpy()
    tr=tr&~target;te=te&target
    if name=='V3toV4':tr=~target
   if not te.any():continue
   tr,te=map(np.flatnonzero,[tr,te])
   assert set(r.iloc[tr].instance_id).isdisjoint(r.iloc[te].instance_id)
   dev=tr[folds[tr]==(fold+1)%5];sub=np.setdiff1d(tr,dev)
   for m in ([name] if job=='modal' else ['behavior_linear','behavior_gbm','gru_text']):
    ep=0
    if m in ['behavior_linear','behavior_gbm'] and job!='modal':P=ns['tabular'](A,tr,te,False,m=='behavior_gbm')
    else:
     args=(True,'gru' if mode=='transfer' else mode,False)
     _,loss,_=ns['fit_neural'](A,sub,dev,dev,*args)
     ep=min(loss,key=loss.get)
     P=ns['fit_neural'](A,tr,te,None,*args,epochs=ep)[0]
    h=r.iloc[te][['study','run','instance_id','arm','known','y','rem_turns','rem_tokens']].copy()
    rows.append(h.assign(landmark=k,method=m,split=name,mode=mode,fold=fold,epoch=ep,p=P[:,0],raw_turns=np.expm1(P[:,1]),raw_tokens=np.expm1(P[:,2])*1e5))
   if smoke:break
  o=pd.concat(rows);o['pred_rem_turns']=o.raw_turns.clip(0,50-k);o['pred_rem_tokens']=o.raw_tokens.clip(0)
  o.to_csv(p.with_suffix('.tmp'),index=False);p.with_suffix('.tmp').replace(p);print(p,flush=True)
  if smoke:sys.exit()
pred=pd.concat([pd.read_csv(p) for p in out.glob('[0-9]*.csv')])
def score(x):
 h=x[x.known]
 return pd.Series(dict(N=len(x),auc=roc_auc_score(h.y,h.p),ap=average_precision_score(h.y,h.p),brier=brier_score_loss(h.y,h.p),mae_turn=(x.rem_turns-x.pred_rem_turns).abs().mean(),mae_token=(x.rem_tokens-x.pred_rem_tokens).abs().mean()))
pred.groupby(['landmark','mode','split','method']).apply(score,include_groups=False).to_csv(out/'scores.csv')
if job=='modal':
 for mode,g in pred.groupby('mode'):
  folder=out/mode;folder.mkdir(exist_ok=True)
  g.to_csv(folder/'modality_linear_predictions.csv',index=False)
  subprocess.run([sys.executable,'s1/paired_modality.py',str(folder)],check=True)
