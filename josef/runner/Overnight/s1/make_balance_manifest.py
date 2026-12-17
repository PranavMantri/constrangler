"""Generate an explicit, outcome-independent run inventory. Not a paid runner."""
import sys,pathlib,json,hashlib,numpy as np,pandas as pd
root,out=map(pathlib.Path,sys.argv[1:3]);out.mkdir(exist_ok=True,parents=True)
a=root/'analysis';v3=pd.read_csv(a/'v3_audit/outcomes.csv');v4=pd.read_csv(a/'v4_audit/outcomes.csv');m=json.loads((a/'neural_router/manifest_v4.json').read_text())
issues=m['issues'][1:];assert len(issues)==50 and {i['instance_id'] for i in issues}==set(v4.instance_id);assert not set(v3.instance_id)&set(v4.instance_id)
models={'DeepSeek':'deepseek/deepseek-v4.1-flash','Gemma':'google/gemma-4-26b-a4b-it'}
# Preserve V4 order and the exact already-frozen GLM L0 randomization schedule.
import random
rows=[];rng=random.Random(47052605)
order=[rng.sample(['L0','D0r','D3r'],3) for _ in issues]
for family,model in models.items():
 for i,issue in enumerate(issues):
  for study,seed,arms in [('V4_extension',4705,issue['order']),('L0_extension',4706,order[i])]:
   for position,arm in enumerate(arms,1):
    rows.append(dict(study=study,family=family,model=model,endpoint='OpenRouter (verify original route and availability)',instance_id=issue['instance_id'],base_commit=issue['base_commit'],issue_index=i+1,arm=arm,seed=seed,position=position,pilot=i<3,status='planned_not_run'))
d=pd.DataFrame(rows);assert len(d)==1200 and not d.duplicated(['study','family','instance_id','arm']).any();assert (d.groupby(['study','family','arm']).size()==50).all();d.to_csv(out/'balance_manifest.csv',index=False)
# Optional endpoint bridge: no pooling across historical and new batches without separate analysis.
g=v3[v3.family=='GLM'];allv={(i,a) for i in g.instance_id.unique() for a in ['C0','C1','C2','C3','C4']};existing=set(zip(g[g.run=='glm_vertex_v3'].instance_id,g[g.run=='glm_vertex_v3'].arm));miss=sorted(allv-existing);assert len(miss)==156
pd.DataFrame(miss,columns=['instance_id','arm']).assign(family='GLM',endpoint='Vertex',seed=4705,status='optional_not_run').to_csv(out/'optional_v3_vertex_bridge.csv',index=False)
print(d.groupby(['study','family']).size().to_string());print('Optional bridge:',len(miss));print('Manifest SHA256:',hashlib.sha256((out/'balance_manifest.csv').read_bytes()).hexdigest())
