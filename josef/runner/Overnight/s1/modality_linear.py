"""Exploratory TF-IDF ablation; use original V5 folds and independently extracted prefixes."""
import sys, pathlib, tempfile, subprocess, os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
root,raw,out=map(pathlib.Path,sys.argv[1:4]);out.mkdir(exist_ok=True,parents=True);a=root/'analysis';q=a/'sequential_predictor'
src=(q/'extract_turns.py').read_text(); needle='rows.append(dict(turn=t, text=text, sha256=hashlib.sha256(text.encode()).hexdigest(),'; assert src.count(needle)==1
src=src.replace(needle,"rows.append(dict(turn=t, note_text=CMD.sub('',note)[:1200], command_text='\\n'.join(CMD.findall(note))[:1200], observation_text=obs[:400], text=text, sha256=hashlib.sha256(text.encode()).hexdigest(),")
needle="'turn', 'sha256', 'text']].to_json";assert src.count(needle)==1;src=src.replace(needle,"'turn', 'sha256', 'text', 'note_text', 'command_text', 'observation_text']].to_json")
with tempfile.TemporaryDirectory() as tmp:
 f=pathlib.Path(tmp)/'extract_modalities.py';f.write_text(src);subprocess.run([sys.executable,str(f),str(root/'inputs/NLP_V3_COMPLETE.zip'),str(raw),str(a/'v3_audit/outcomes.csv'),str(a/'v4_audit/outcomes.csv'),tmp],check=True);t=pd.read_json(pathlib.Path(tmp)/'turn_texts.jsonl',lines=True)
idx=pd.read_csv(q/'turn_index.csv');keys=['study','run','instance_id','arm','turn'];assert t[keys+['sha256']].equals(idx[keys+['sha256']]);t=t.merge(idx,on=keys+['sha256'],validate='one_to_one');print('Raw prefix hash parity confirmed',len(t),flush=True)
orig=pd.read_csv(q/'seq_predictions.csv');key=keys[:-1];t=t.sort_values(keys)
mods=('note_text','command_text','observation_text');methods={'context':(False,()),'behavior':(True,()),'notes':(False,mods[:1]),'commands':(False,mods[1:2]),'observations':(False,mods[2:]),'commands_observations':(False,mods[1:]),'full_text':(False,mods),'behavior_notes':(True,mods[:1]),'behavior_commands_observations':(True,mods[1:]),'behavior_full':(True,mods)}
rows=[]
for k in (1,3,5,10):
 r=orig[(orig.landmark==k)&(orig.method=='context_means')][key+['fold','known','y','rem_turns','rem_tokens']].reset_index(drop=True)
 s=t[t.turn<=k].groupby(key,sort=False);agg=s[['input_tokens','output_tokens','words','write_attempt','test_invocation','repeated_command','error_seen','action_valid','has_returncode','returncode_zero']].sum();agg[['input_tokens','output_tokens','words']]=np.log1p(agg[['input_tokens','output_tokens','words']]);texts=s[list(mods)].agg(lambda v:'\n'.join(v.astype(str)))
 n=len(r);r=r.merge(agg.reset_index(),on=key,validate='one_to_one').merge(texts.reset_index(),on=key,validate='one_to_one');assert len(r)==n
 b=agg.columns.tolist();R=np.c_[np.log1p(r.rem_turns),np.log1p(r.rem_tokens/1e5)]
 for fold in range(5):
  tr=np.flatnonzero(r.fold.ne(fold));te=np.flatnonzero(r.fold.eq(fold));assert not set(r.instance_id.iloc[tr])&set(r.instance_id.iloc[te]);enc=OneHotEncoder(handle_unknown='ignore').fit(r.iloc[tr][['study','run','arm']]);ctx=(enc.transform(r.iloc[tr][['study','run','arm']]),enc.transform(r.iloc[te][['study','run','arm']]))
  sc=StandardScaler().fit(r.iloc[tr][b]);beh=(csr_matrix(sc.transform(r.iloc[tr][b])),csr_matrix(sc.transform(r.iloc[te][b])));m={}
  for col in mods:
   v=TfidfVectorizer(max_features=4096,min_df=2,ngram_range=(1,2),sublinear_tf=True,token_pattern=r'(?u)\b\w+\b');m[col]=(v.fit_transform(r.iloc[tr][col]),v.transform(r.iloc[te][col]))
  known=r.known.iloc[tr].to_numpy();y=r.y.iloc[tr].to_numpy()
  for name,(behavior,parts) in methods.items():
   x=[ctx]+([beh] if behavior else [])+[m[col] for col in parts];xtr=hstack([v[0] for v in x],format='csr');xte=hstack([v[1] for v in x],format='csr')
   prob=LogisticRegression(C=.2,max_iter=2000).fit(xtr[known],y[known]).predict_proba(xte)[:,1];res=Ridge(alpha=20,solver='lsqr').fit(xtr,R[tr]).predict(xte);o=r.iloc[te][key+['fold','known','y','rem_turns','rem_tokens']].copy();o['landmark']=k;o['method']=name;o['p']=prob;o['pred_rem_turns']=np.expm1(res[:,0]).clip(0,50-k);o['pred_rem_tokens']=(np.expm1(res[:,1])*1e5).clip(0);rows.append(o)
 print('completed k=',k,flush=True)
pred=pd.concat(rows,ignore_index=True);pred.to_csv(out/'modality_linear_predictions.csv',index=False)
def metric(g):
 h=g[g.known];return pd.Series(dict(n=len(g),n_known=len(h),auroc=roc_auc_score(h.y,h.p),auprc=average_precision_score(h.y,h.p),brier=brier_score_loss(h.y,h.p),mae_turns=(g.pred_rem_turns-g.rem_turns).abs().mean(),mae_tokens=(g.pred_rem_tokens-g.rem_tokens).abs().mean()))
met=pred.groupby(['landmark','method']).apply(metric,include_groups=False).reset_index();met.to_csv(out/'modality_linear_metrics.csv',index=False);print(met[met.landmark==3].round(4).to_string(index=False))
