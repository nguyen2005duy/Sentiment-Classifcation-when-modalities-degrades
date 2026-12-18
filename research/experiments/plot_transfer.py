from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'results/seed_source.csv')
fig,axs=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
for ax,d in zip(axs,['CMU-MOSEI','MELD']):
    sub=df[(df.dataset==d)&(df.scope=='archive')].set_index(['contrast','view'])
    for j,k in enumerate(['t','a','v']):
        for h,(name,col) in enumerate([('clean','#9c471c'),('triple','#116e6a')]):
            r=sub.loc[('marginal '+k,name)]
            y=j+(h-.5)*.25
            ax.plot([r.low,r.high],[y,y],color=col,lw=2)
            ax.scatter([r.estimate],[y],s=48,color=col,zorder=3,label=('Clean' if h==0 else 'Combined degradation') if j==0 else None)
    ax.set_yticks(range(3),['Text','Audio','Vision']);ax.set_ylim(2.5,-.5)
    ax.set_xlim(-1.85,1);ax.axvline(0,color='#728096',lw=1);ax.grid(axis='x',alpha=.2)
    ax.spines[['left','top','right']].set_visible(False)
    ax.set_title(d);ax.set_xlabel('Marginal change in UAR (points)')
fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False)
fig.suptitle('Effect of filtering each modality · 95% seed and source intervals',fontsize=13)
fig.tight_layout(rect=(0,.10,1,1));fig.savefig(root/'figures/channel_transfer.png',dpi=190,bbox_inches='tight')
