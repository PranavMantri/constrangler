import json,sys,hashlib,tarfile,zipfile
import pandas as pd,numpy as np
from pathlib import Path
from detectors import parse
from StageA.protocol import inspect_note
out=Path('out')
out.mkdir(exist_ok=True)
def features(t,a):
 b=parse(t); n=len(b);e=np.flatnonzero(b.edit)
 notes=[((m['extra'].get('model_response') if m.get('extra',{}).get('interrupt_type')=='FormatError' else m.get('content')) or '').split('```mswea_bash_command')[0] for m in t['messages'] if m['role']=='assistant' or m.get('extra',{}).get('interrupt_type')=='FormatError']
 labels=[inspect_note(x,a.rstrip('r') if a.startswith('D') else 'D0') for x in notes]
 patch=t['info'].get('submission') or ''
 return dict(first=b.input.iloc[0],pre=e[0] if len(e) else n,post=n-e[0]-1 if len(e) else 0,edited=int(len(e)>0),revision=max(0,len(e)-1),retests=max(0,b.test.sum()-1),reject_rate=b.rejected.mean(),note_words=b.words.mean(),note_command=sum(map(len,notes))/max(1,b.chars.sum()),labels=np.mean([x['complete_labels'] for x in labels]),json_rate=np.mean([x['json_object'] for x in labels]),nested=np.mean([x['nested_groups'] for x in labels]),patch_hash=hashlib.sha256(patch.encode()).hexdigest() if patch else '',path=' '.join(b.cat),**{k:b[k].sum() for k in ['edit','search','test','repeat','bad_rc','repeat_search']})
def collect():
 rows=[]
 def add(s,f,i,a,t,x,provider):
  r=dict(study=s,family=f,provider=provider,issue=i,arm=a,steps=x['steps'],tokens=x['input_tokens']+x['output_tokens'],cost=x['recorded_cost_usd'],success=x['success'],stop=x['exit'])
  rows.append(dict(**r,**features(t,a)))
 if not (out/'archive.csv').exists():
  with zipfile.ZipFile('v5/inputs/NLP_V3_COMPLETE.zip') as z:
   for x in pd.read_csv('v5/analysis/v3_audit/outcomes.csv').to_dict('records'):
    i,a,f=x['instance_id'],x['arm'],x['family']
    add('V3',f,i,a,json.loads(z.read(f"runs/{x['run']}/{i}/{a}/trajectory.json")),x,x['run'])
  with tarfile.open('v5/inputs/NLP_V4_FINAL.tar.gz') as tf:
   for x in pd.read_csv('v5/analysis/v4_audit/outcomes.csv').to_dict('records'):
    i,a=x['instance_id'],x['arm']
    add('V4','GLM',i,a,json.load(tf.extractfile(f'Dec17/runs/v4_vertex/{i}/{a}/trajectory.json')),x,'Vertex')
  for p in Path('glm/runs/v5_control').glob('*/*/result.json'):
   add('L0','GLM',p.parent.parent.name,p.parent.name,json.loads(p.with_name('trajectory.json').read_text()),json.loads(p.read_text()),'Vertex')
  assert len(rows)==1350
  pd.DataFrame(rows).to_csv(out/'archive.csv',index=False)
 rows=[]
 state=Path(sys.argv[1] if len(sys.argv)>1 else 'StageA/state')
 for s in ['core','fresh','panel']:
  csv=state/(s+'_observed.csv')
  if not csv.exists():continue
  for x in pd.read_csv(csv).to_dict('records'):
   i,a,f=x['instance_id'],x['arm'],x['family']
   p=state/'runs'/s/f/i/a
   add(('V4' if x['seed']==4705 else 'L0') if s=='core' else s,f,i,a,json.loads((p/'trajectory.json').read_text()),x,json.loads((p/'batch.json').read_text())['route']['name'])
 d=pd.concat([pd.read_csv(out/'archive.csv'),pd.DataFrame(rows)],ignore_index=True)
 assert not d.duplicated(['study','family','issue','arm']).any()
 d.to_csv(out/'cells.csv',index=False)
 print(len(d),'observed')
if __name__=='__main__':collect()
