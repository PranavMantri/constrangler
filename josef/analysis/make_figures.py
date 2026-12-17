"""Generate data-driven companion figures for the study."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root/'outputs'
runs = pd.read_csv(root/'inputs/runs_2546.csv')
runs = runs[runs.study=='V4']
colors = ['#246294','#ad5218','#238060']
fig,axes = plt.subplots(1,3,figsize=(11,4),layout='constrained')
for ax,(name,group),color in zip(axes,runs.groupby('family'),colors):
    for arm,g in group.groupby('arm'):
        x,y = g.tokens.mean()/1000,100*g.success.mean()
        ax.scatter(x,y,facecolor='white' if arm=='D0' else color,edgecolor=color)
        ax.annotate(arm,(x,y),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(title=name,xlabel='Mean tokens (thousands)',ylim=(0,85))
    ax.margins(x=.18)
axes[0].set_ylabel('Known repairs (%)')
fig.savefig(out/'prompts.pdf')
fig,axes = plt.subplots(1,3,figsize=(11,4),layout='constrained')
c = pd.read_csv(out/'contrasts.csv')
keys = ['D3','headings','order','D4_vs_D1','D5_vs_D1','D6_vs_D1','D7_vs_D1']
for ax,m,label in zip(axes,['steps','tokens','success'],['Turns (%)','Tokens (%)','Solved (pp)']):
    s = c[(c.scope=='all')&(c.metric==m)].set_index('test').loc[keys]
    ax.axvline(0,color='0.8')
    ax.errorbar(s.delta,np.arange(7),xerr=[s.delta-s.low,s.high-s.delta],fmt='o',color=colors[0])
    ax.set_yticks(range(7),['Content','Headings','Order','Hierarchy','JSON','Closure','Grouping'] if ax is axes[0] else ['']*7)
    ax.invert_yaxis()
    ax.set_xlabel(label)
fig.savefig(out/'dimensions.pdf')
fig,axes = plt.subplots(1,3,figsize=(11,4),layout='constrained')
for ax,(name,group),color in zip(axes,runs.groupby('family'),colors):
    for base in [True,False]:
        g = group[(group.arm=='D0')==base].dropna(subset=['success'])
        x = np.arange(0,501)
        y = [100*((g.tokens<=k*1000)&(g.success==1)).mean() for k in x]
        ax.step(x,y,where='post',color='0.25' if base else color,label='D0' if base else 'D1–D8')
    ax.set(title=name,xlabel='Token budget (thousands)',ylim=(0,80))
axes[0].set_ylabel('Runs solved within budget (%)')
axes[0].legend()
fig.savefig(out/'budget.pdf')
