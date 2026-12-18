"""Visualize paired schedule effects with source-group uncertainty."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'results/schedule_contrasts.csv')
names=['Clean','Single','Pairs','All three','Unseen single','Unseen combined']
fig,axs=plt.subplots(1,2,sharex=True,sharey=True,figsize=(10,5.6))
for ax,d in zip(axs,['CMU-MOSEI','MELD']):
    ax.axvline(0,color='#597486',lw=1)
    for j,(k,label,color) in enumerate([('balanced','Balanced','#067769'),('shuffle','Shuffled','#8360a7'),('random','Uniform random','#567b9a'),('adaptive','Adaptive','#c25522')]):
        z=df[(df.dataset==d)&(df.method==k)&(df.control=='paired')].set_index('view').loc[names]
        ax.errorbar(z.uar_delta,[i+(j-1.5)*.19 for i in range(6)],xerr=[z.uar_delta-z.lo,z.hi-z.uar_delta],
                    color=color,lw=1.35,fmt='o',ms=4,label=label,capsize=2)
    ax.set_title(d,weight='bold')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(6),names)
    ax.grid(axis='y',alpha=.14)
axs[0].set_ylim(5.6,-.6)
fig.suptitle('Does varying the degraded inputs improve recognition?',weight='bold',fontsize=15,y=.98)
fig.text(.5,.892,'Change in UAR versus paired training, in percentage points with 95% source-group intervals',ha='center')
fig.subplots_adjust(top=.80,bottom=.18,left=.18,right=.98,wspace=.08)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc='lower center',frameon=False)
fig.text(.56,.08,'Positive values favor the alternative schedule. Unseen conditions were excluded from training.',ha='center',fontsize=9)
fig.savefig(root/'figures/schedule.png',dpi=140)
