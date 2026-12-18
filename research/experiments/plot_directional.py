from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parents[1]
df=pd.read_csv(r/'results/directional_effects.csv')
sub=df[(df.control=='base') & (df.arch=='Average')]
fig,axes=plt.subplots(1,2,figsize=(10,6.3),sharex=True,sharey=True)
names=['symmetric','gated','ungated','directional','boundary','balanced','brier']
for ax,d in zip(axes,['CMU-MOSEI','MELD']):
    ax.axvline(0,color='#456280',lw=1)
    ax.axhspan(2.58,3.42,color='#edf6f3',zorder=-1)
    for j,(view,label,color) in enumerate([('Clean','Clean','#586f96'),('Triple','Three changes','#007c72'),('Noisy ASR','Three changes with noisy ASR','#bf511e')]):
        z=sub[(sub.dataset==d)&(sub.view==view)].set_index('method').loc[names]
        ax.errorbar(z.delta,[i+.21*(j-1) for i in range(len(names))],xerr=[z.delta-z.lo,z.hi-z.delta],label=label,
                    fmt='o',color=color,ms=4,lw=1.3,capsize=2)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(len(names)),['Symmetric','Correct only','One-sided','Directional','Capped target','Class-balanced','Weighted Brier'])
    ax.set_title(d,weight='bold')
axes[0].set_ylim(6.6,-.6)
fig.subplots_adjust(left=.175,right=.98,top=.79,bottom=.19,wspace=.09)
fig.suptitle('Does a one-sided training loss improve sentiment recognition?',weight='bold',fontsize=14,y=.98)
fig.text(.55,.875,'UAR change in percentage points versus paired training, averaged across two architectures and six seeds',ha='center',fontsize=9.5)
fig.text(.55,.083,'Positive values favor the extra loss. Bars show paired 95% source-group intervals.',ha='center',fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.savefig(r/'figures/directional.png',dpi=145)
