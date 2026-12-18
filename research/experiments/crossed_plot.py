from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
data=pd.read_csv(R/'results/crossed_effects.csv')
x=data[data.metric=='difference']
fig,axes=plt.subplots(1,2,figsize=(7.15,2.58),gridspec_kw={'width_ratios':[1.18,1]})
labels=['MOSEI test','MELD test','MOSEI validation','MELD validation']
a,b=axes
a.axvline(0,ls='--',lw=.7,c='#66717c')
for j,((split,ds),g) in enumerate(x.groupby(['split','dataset'])):
    c='#006466' if j<2 else '#924119'
    r=g[(g.view=='mask')&(g.method=='matched')].iloc[0]
    a.errorbar(r.score,3-j,xerr=[[r.score-r.family_low],[r.family_high-r.score]],color=c,capsize=3,lw=1.4,fmt='o',ms=4)
    for k,view in enumerate(['visible','mask','absent']):
        v=g[g.view==view].set_index('method').loc[['matched','shift','blend','beam_first','beam_embed']].score.values
        b.scatter(v,np.full(5,3-j+(1-k)*.18),marker=['o','s','^'][k],s=16,edgecolors='white',linewidths=.35,color=['#106673','#9e5027','#445064'][k],label=['Visible','Masked','Absent'][k] if j==0 else None)
for ax in axes:
    ax.set_axisbelow(True);ax.grid(axis='x',color='#dae0e6',lw=.55)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=3,labelsize=8)
    ax.set_ylim(-.48,3.48)
    ax.set_yticks([3,2,1,0],labels if ax is a else [])
    ax.set_xlabel('Switching difference (points)',fontsize=8)
a.set_xticks([0,5,10,15,20,25]);a.set_xlim(-1,26)
b.set_xlim(0,22);b.set_xticks([0,5,10,15,20])
a.set_title('Greedy transcript, masked video',loc='left',weight='bold',fontsize=9)
b.set_title('Five transcript strategies per view',loc='left',weight='bold',fontsize=9)
b.legend(loc='lower center',bbox_to_anchor=(.48,-.46),fontsize=7,ncol=3,frameon=False,columnspacing=.8,handletextpad=.2)
fig.subplots_adjust(left=.155,bottom=.30,top=.875,right=.99,wspace=.11)
fig.savefig(R/'paper/crossed/switching.pdf',bbox_inches='tight',pad_inches=.035)
fig.savefig(R/'figures/crossed.png',bbox_inches='tight',dpi=200)
