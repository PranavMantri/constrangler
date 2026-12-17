"""Frozen historical RoBERTa: same full turn text, no truncation beyond original character truncation."""
import os,hashlib,sqlite3,argparse,importlib.metadata
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--threads',type=int,default=4);p.add_argument('--smoke',action='store_true');a=p.parse_args();D=a.data
import spacy,torch
torch.set_num_threads(a.threads); assert importlib.metadata.version('en-core-web-trf')=='3.8.0'
t=pd.read_json(D/'texts.jsonl.gz',lines=True,compression='gzip');assert t.sha256.is_unique
assert all(hashlib.sha256(x.encode()).hexdigest()==h for h,x in zip(t.sha256,t.text))
z=np.load(D/'historical_embeddings.npz',allow_pickle=False);vec=dict(zip(z['sha256'],z['embedding']));assert set(vec)<=set(t.sha256)
db=sqlite3.connect(D/('smoke_cache.sqlite' if a.smoke else 'new_embeddings.sqlite'));db.execute('create table if not exists vectors(h text primary key,x blob not null)');db.execute('create table if not exists metadata(k text primary key,v text not null)');cfg='en_core_web_trf=3.8.0;spacy='+spacy.__version__+';last-layer mean full original text';prior=db.execute("select v from metadata where k='config'").fetchone();assert prior is None or prior[0]==cfg;db.execute('insert or ignore into metadata values(?,?)',('config',cfg));db.commit()
valid_hashes=set(t.sha256)
for h,b in db.execute('select h,x from vectors'):
 assert h not in vec and h in valid_hashes;v=np.frombuffer(b,np.float32);assert v.shape==(768,) and np.isfinite(v).all();vec[h]=v
q=t[~t.sha256.isin(vec)].copy();print('Cached',len(vec),'missing',len(q),flush=True)
if a.smoke:q=q.head(4)
nlp=spacy.load('en_core_web_trf',exclude=['tagger','parser','attribute_ruler','lemmatizer','ner'])
if a.smoke:
 historic=t[t.sha256.isin(z['sha256'])].sample(4,random_state=4705)
 for h,doc in zip(historic.sha256,nlp.pipe(historic.text,batch_size=4)):
  v=np.asarray(doc._.trf_data.last_hidden_layer_state.dataXd).mean(0).astype(np.float32);old=vec[h];cos=float(np.dot(v,old)/(np.linalg.norm(v)*np.linalg.norm(old)));print('historical encoder cosine',h,cos,flush=True);assert cos>0.999, 'Encoder differs from historical cache'
for i,(h,doc) in enumerate(zip(q.sha256,nlp.pipe(q.text,batch_size=16)),1):
 v=np.asarray(doc._.trf_data.last_hidden_layer_state.dataXd).mean(0).astype(np.float32);assert v.shape==(768,) and np.isfinite(v).all();vec[h]=v;db.execute('insert into vectors values(?,?)',(h,v.tobytes()))
 if i%100==0:db.commit();print('encoded',i,'/',len(q),flush=True)
db.commit();db.close()
if not a.smoke:
 assert set(t.sha256)==set(vec);f=D/'embeddings.tmp.npz';np.savez_compressed(f,sha256=t.sha256.to_numpy().astype('U64'),embedding=np.stack([vec[h] for h in t.sha256]),model=np.array(cfg));f.replace(D/'embeddings.npz');print('Complete',len(vec),flush=True)
else:print('Encoder smoke passed',len(q),flush=True)
