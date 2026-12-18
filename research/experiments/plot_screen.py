from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
s=pd.read_csv(root/'results/screen_stress.csv')
t=s.groupby(['model','dataset','mask','asr','method']).recall.mean().unstack()*100
print(t.groupby(['model','dataset']).mean().round(2))
print(t.mean(), (t.logit>t.minimum).sum(),(t.logit>t.two).sum(),(t.logit==t.two).sum())
print(t.logit.min(),t.logit.max())
print('vs two', (t.logit-t.two).describe())
print('precision',s.query("method=='logit'").precision.mean())
fig,ax=plt.subplots(figsize=(9,4.7))
for i,(model,d) in enumerate(t.index.droplevel([2,3]).unique()):
    a=t.loc[(model,d)]
    for j,(k,label,col) in enumerate([('minimum','Lowest confidence','#8b99a6'),('two','Two largest drops','#d07c2c'),('logit','All three drops','#007d74')]):
        val=a[k].mean()
        ax.scatter(val,i+.15*(j-1),c=col,s=68,label=label if i==0 else None,zorder=3)
ax.set_yticks(range(6),[m+'    '+d for m,d in t.index.droplevel([2,3]).unique()])
ax.invert_yaxis()
ax.set_xlim(0,104)
ax.set_ylim(5.5,-.5)
ax.set_xlabel('Share of otherwise missed failures detected (%)')
ax.grid(axis='x',alpha=.23)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
fig.suptitle('Which combined failures can isolated tests predict?',weight='bold',fontsize=15,y=.98)
fig.text(.5,.872,'Test 5% of clips that passed clean and individual tests. Means over six conditions and three seeds.',ha='center',fontsize=10)
fig.legend(ncol=3,loc='lower center',frameon=False)
fig.subplots_adjust(left=.25,right=.97,top=.82,bottom=.21)
fig.savefig(root/'figures/screen_joint.png',dpi=130)
