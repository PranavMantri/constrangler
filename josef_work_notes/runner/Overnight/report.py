import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
d=pd.read_csv('out/cells.csv');rng=np.random.default_rng(4705)
rows=[]
for (s,f),g in d.groupby(['study','family']):
 for a,b in [('C3','C0'),('D3','D0'),('D3r','L0'),('L0','D0r'),('D3r','D0r'),('D4','D1'),('D5','D1'),('D6','D1'),('D7','D1'),('D1','D3'),('D8','D3'),('D2','D1')]:
  z=g[g.arm==a].merge(g[g.arm==b],on='issue',suffixes=('_a','_b'))
  if s=='V3':z=z[z.provider_a==z.provider_b]
  if not len(z):continue
  for k in ['steps','tokens','cost','success','pre','post','revision','search','test','repeat','reject_rate','first']:
   x=(z[k+'_a']-z[k+'_b']).dropna().values
   if len(x):
    l,h=np.quantile(rng.choice(x,(2000,len(x))).mean(1),[.025,.975])
    rows.append([s,f,a+' - '+b,k,len(x),x.mean(),l,h])
t=pd.DataFrame(rows,columns=['study','family','pair','metric','n','change','lo','hi'])
t.to_csv('out/paired.csv',index=False)
d.groupby(['study','family','arm']).agg(n=('steps','size'),known=('success','count'),repairs=('success','sum'),steps=('steps','mean'),tokens=('tokens','mean'),cost=('cost','sum')).to_csv('out/summary.csv')
with PdfPages('out/Results.pdf') as pdf:
 for (s,f),g in d.groupby(['study','family']):
  fig,axes=plt.subplots(3,1,figsize=(8,10))
  fig.suptitle(f'{s}   /   {f}     •    {len(g)} observed runs',fontsize=18)
  for ax,k in zip(axes,['steps','tokens','cost']):
   for a,v in g.groupby('arm'):
    v=v.sort_values(k)
    ax.step([0,*v[k]],[0,*v.success.fillna(0).cumsum()/len(v)],where='post',label=f'{a}   n={len(v)}')
   ax.set(xlabel=k if k!='cost' else 'Recorded USD',ylabel='Verified fraction',ylim=(0,1))
   ax.grid(alpha=.2);ax.legend(loc='center left',bbox_to_anchor=(1,0.5),fontsize=8)
  fig.text(.08,.015,'Failures remain in the denominator. Unknown outcomes count as zero here. Partial arms may differ in coverage.',fontsize=8)
  fig.tight_layout(rect=(0,.04,1,.96));pdf.savefig(fig);plt.close(fig)
print(t[t.metric=='steps'].to_string(index=False))
