from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1]
R=root/'results'
x=pd.read_csv(R/'holdout_summary.csv')
x=x[x.metric=='joint']
bound=np.ceil(max(abs(x.low.min()),abs(x.high.max())))+1
fig,axes=plt.subplots(1,2,figsize=(10,4.1),sharey=True)
colors=['#166b79','#b55229']
for ax,ds in zip(axes,['CMU-MOSEI','MELD']):
    ax.axvline(0,color='#6b7a8a',lw=1)
    for j,c in enumerate(['matched','beam_embed','mean']):
        for k,study in enumerate(['beam','holdout']):
            a=x[(x.dataset==ds)&(x.control==c)&(x.study==study)].iloc[0]
            y=2-j+.12-.24*k
            ax.errorbar(a.delta,y,xerr=[[a.delta-a.low],[a.high-a.delta]],fmt='o',markersize=6,capsize=3,lw=1.8,color=colors[k])
    ax.set_xlim(-bound,bound)
    ax.set_ylim(-.46,2.46)
    ax.set_title(ds,loc='left',fontsize=13,color='#102c43',weight='bold')
    ax.set_yticks([2,1,0],['One greedy transcript','Two beam embeddings','Two alignment scores'])
    ax.set_axisbelow(True);ax.grid(axis='x',color='#dce4e7',lw=.6)
    ax.tick_params(length=0,pad=6,labelsize=10)
    for spine in ax.spines.values():spine.set_visible(False)
fig.subplots_adjust(left=.226,right=.97,bottom=.25,top=.86,wspace=.13)
fig.text(.6,.127,'UAR change in percentage points relative to each control',ha='center',fontsize=11)
fig.legend([Line2D([],[],color=c,marker='o') for c in colors],['Discovery probe','Validation sources'],loc='lower center',bbox_to_anchor=(.6,-.007),ncol=2,frameon=False)
fig.savefig(root/'figures/beam_validation.png',dpi=180,bbox_inches='tight')
