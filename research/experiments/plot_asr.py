"""Show clean and degraded classification trade-offs with paired intervals."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
R=root/'results'
df=pd.read_csv(R/'asr_contrasts.csv')
pick=json.loads((R/'asr_pick.json').read_text())['pick']
names={'zero':'Protect clean text','swap':'Unrelated text','blend':'25% interpolation',
       'extend':'Extrapolation','filtered':'Matched filtered ASR','noise':'Matched noisy ASR',
       'random':'Random ASR change','isotropic':'Random direction','nearest':'Neighbor ASR change'}
fig,axes=plt.subplots(1,2,figsize=(11,6.8),sharex=True,sharey=True)
for ax,d in zip(axes,['CMU-MOSEI','MELD']):
    sub=df[(df.dataset==d)&(df.arch=='Average')&(df.control=='base')]
    ax.axvline(0,color='#43627b',lw=.9)
    for j,(v,c,label) in enumerate([('Clean','#526caa','Clean'),('Triple','#008071','Three changes'),('Noisy combined','#cd511b','Three changes with noisier ASR')]):
        z=sub[sub.view==v].set_index('method').loc[list(names)]
        ax.errorbar(z.delta,[i+(j-1)*.23 for i in range(len(z))],xerr=[z.delta-z.lo,z.hi-z.delta],
                    fmt='o',color=c,ms=4,lw=1.2,capsize=1.5,label=label)
    ax.set_yticks(range(len(names)),[name+(' *' if k==pick else '') for k,name in names.items()])
    ax.set_title(d,weight='bold')
    ax.grid(axis='y',alpha=.12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_ylim(len(names)-.4,-.6)
fig.suptitle('What changes when the clean transcript is preserved during training?',weight='bold',fontsize=14,y=.975)
fig.text(.57,.9,'UAR change versus paired training in percentage points, averaged over two models and three seeds',ha='center',fontsize=10)
fig.subplots_adjust(left=.22,right=.98,top=.82,bottom=.17,wspace=.09)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False)
note='* Selected on MOSEI development data.' if pick!='base' else 'Development rule selected the baseline.'
fig.text(.55,.08,note+' Bars show paired 95% source-group intervals.',ha='center',fontsize=9)
fig.savefig(root/'figures/asr_training.png',dpi=140)
