"""V6 Stage 1: deterministic audit on frozen V5 inputs, no model API calls."""
import argparse, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
p=argparse.ArgumentParser();p.add_argument('v5',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
r=a.v5/'analysis'; q=pd.read_csv(r/'sequential_predictor/seq_predictions.csv');q['family']=q.run.str.split('_').str[0].map({'deepseek':'DeepSeek','gemma':'Gemma','glm':'GLM'});assert q.family.notna().all()
q['bounded_turns']=q.pred_rem_turns.clip(lower=0,upper=50-q.landmark);q['bounded_tokens']=q.pred_rem_tokens.clip(lower=0)
q['invalid_turns']=q.pred_rem_turns.ne(q.bounded_turns);q['invalid_tokens']=q.pred_rem_tokens.ne(q.bounded_tokens)
for typ in ('turns','tokens'):
 q['mae_raw_'+typ]=(q['pred_rem_'+typ]-q['rem_'+typ]).abs();q['mae_clipped_'+typ]=(q['bounded_'+typ]-q['rem_'+typ]).abs()
cols=['invalid_turns','invalid_tokens','mae_raw_turns','mae_clipped_turns','mae_raw_tokens','mae_clipped_tokens']
g=q.groupby(['landmark','method']); out=g[cols].agg({'invalid_turns':'sum','invalid_tokens':'sum',**{x:'mean' for x in cols[2:]}}).join(g.size().rename('n')).reset_index();out.to_csv(a.out/'resource_bounds.csv',index=False)
q.loc[q.invalid_turns|q.invalid_tokens].to_csv(a.out/'invalid_predictions.csv',index=False)
def metrics(g):
 h=g[g.known];return pd.Series(dict(n=len(g),n_known=len(h),issues=g.instance_id.nunique(),prevalence=h.y.mean(),auroc=roc_auc_score(h.y,h.p) if h.y.nunique()==2 else np.nan,auprc=average_precision_score(h.y,h.p) if h.y.nunique()==2 else np.nan,brier=brier_score_loss(h.y,h.p) if len(h) else np.nan,mae_turns=g.mae_clipped_turns.mean(),mae_tokens=g.mae_clipped_tokens.mean()))
q.groupby(['study','family','landmark','method']).apply(metrics,include_groups=False).reset_index().to_csv(a.out/'forecast_by_cohort_model.csv',index=False)
# deterministic, prespecified case categories using k=3 OOF predictions (all cases; do not claim confirmatory inference)
k=q[(q.landmark==3)&q.known]; key=['study','run','instance_id','arm']; w=k[k.method=='gru_text'].merge(k[k.method=='behavior_gbm'],on=key,suffixes=('_gru','_gbm'),validate='one_to_one');assert (w.y_gru==w.y_gbm).all()
y=w.y_gru; e1=(w.p_gru-y).abs();e2=(w.p_gbm-y).abs();w['gru_abs_error']=e1;w['gbm_abs_error']=e2;w['abs_error_gap']=e2-e1
cases=[]
for name,score,mask in [('gru_advantage',e2-e1,e1<.5),('gbm_advantage',e1-e2,e2<.5),('both_confident_wrong',np.minimum(e1,e2),(e1>=.7)&(e2>=.7)),('both_uncertain',-(w.p_gru-.5).abs()-(w.p_gbm-.5).abs(),(w.p_gru-.5).abs().le(.1)&(w.p_gbm-.5).abs().le(.1)),('turn_underestimate',w.rem_turns_gru-w.bounded_turns_gru,w.rem_turns_gru>w.bounded_turns_gru),('turn_overestimate',w.bounded_turns_gru-w.rem_turns_gru,w.bounded_turns_gru>w.rem_turns_gru)]:
 s=w.loc[mask,key+['y_gru','p_gru','p_gbm','rem_turns_gru','bounded_turns_gru','bounded_turns_gbm']].copy();s['score']=score[mask];s=s.sort_values(['score']+key,ascending=[False]+[True]*len(key)).drop_duplicates('instance_id').head(3);s.insert(0,'category',name);cases.append(s)
pd.concat(cases).to_csv(a.out/'error_cases_k3.csv',index=False)
# fixed bins, descriptive calibration by landmark
q['bin']=pd.cut(q.p,np.linspace(0,1,11),include_lowest=True);q[q.known].groupby(['landmark','method','bin'],observed=True).agg(n=('y','size'),predicted=('p','mean'),observed=('y','mean')).reset_index().to_csv(a.out/'calibration_bins.csv',index=False)
v3=pd.read_csv(r/'v3_audit/outcomes.csv');v4=pd.read_csv(r/'v4_audit/outcomes.csv').assign(family='GLM',run='glm_vertex_v4'); both=pd.concat([v3.assign(study='V3'),v4.assign(study='V4')]);both.groupby(['study','family','run','arm']).agg(n=('instance_id','size'),issues=('instance_id','nunique'),mean_cost=('recorded_cost_usd','mean'),total_cost=('recorded_cost_usd','sum')).reset_index().to_csv(a.out/'design_inventory.csv',index=False)
# 900 V4 missing, 300 L0 other-family missing; 150 GLM L0 awaiting import. Historical costs only.
rows=[]
for family in ['DeepSeek','Gemma']:
 c=v3[v3.family==family].recorded_cost_usd.mean()
 for stage,n in [('V4_complete_9_arms',450),('L0_complete_3_arms',150)]: rows.append(dict(family=family,stage=stage,new_runs=n,historical_mean_cost=c,base_cost=n*c,stress_2x=n*c*2,stress_4x=n*c*4))
pd.DataFrame(rows).to_csv(a.out/'historical_cost_scenarios.csv',index=False)
print('invalid turns',q.invalid_turns.sum(),'invalid tokens',q.invalid_tokens.sum());print(pd.DataFrame(rows).to_string(index=False));print('done')
