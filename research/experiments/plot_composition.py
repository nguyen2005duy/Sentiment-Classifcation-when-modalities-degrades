from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'results/composition_contrasts.csv')
fig,axes=plt.subplots(1,3,figsize=(11.8,4.8),sharey=True)
tests=[('pairs','mixed','Pairs vs. singles + triples'),('dropout','effect','Modality dropout'),('corruption','effect','Triple training vs. clean')]
for ax,(a,b,title) in zip(axes,tests):
    ax.set_title(title,weight='bold',fontsize=11)
    ax.axvline(0,c='#6b8294',lw=.8)
    z=df[(df.a==a)&(df.b==b)]
    for k,(view,label,col) in enumerate([('Clean','Clean','#4d739f'),('Triple','Three changes','#00796e'),('Noisy ASR','Three changes + noisy ASR','#c56120')]):
        zz=z[z.view==view].set_index(['architecture','dataset']).sort_index()
        ys=[i+(k-1)*.23 for i in range(4)]
        ax.errorbar(zz.delta,ys,xerr=[zz.delta-zz.lo,zz.hi-zz.delta],label=label,fmt='o',ms=4,c=col,capsize=2,lw=1.35)
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(4),[f'{i}   {j}' for i,j in zz.index])
    ax.tick_params(length=0)
    ax.grid(axis='y',alpha=.16)
axes[0].set_ylim(3.55,-.55)
fig.suptitle('Training effects on balanced sentiment recall',fontsize=15,weight='bold',y=.98)
fig.text(.55,.86,'UAR change in percentage points with paired 95% source-group intervals. Axes differ by panel.',ha='center',fontsize=10)
fig.subplots_adjust(top=.73,bottom=.20,left=.17,right=.98,wspace=.2)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False)
fig.savefig(root/'figures/composition.png',dpi=145)
