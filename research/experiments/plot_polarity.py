"""Plot changes in class recall using archived benchmark probabilities."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
a=np.load(root/'results/submission_benchmark.npz')
assert list(a['condition'][4:8])==['Filtered audio + Whisper'+s for s in ('',' + S1',' + S3',' + dark cloth')]
fig,axes=plt.subplots(1,2,figsize=(10,4.6),sharex=True)
for ax,d in zip(axes,['CMU-MOSEI','MELD']):
    keep=a['dataset']==d
    y=a['label'][keep]
    pred=a['probabilities'][:,:3,4:8].argmax(-1)[...,keep].astype(float)
    change=(pred[:,:,1:]-pred[:,:,:1]).mean((0,1))*100
    neg=-change[:,y==0].mean(1)
    pos=change[:,y==1].mean(1)
    ax.axvline(0,c='#8596a5',lw=.9)
    for i,(vals,title,color) in enumerate([(pos,'Positive recall','#ac3650'),(neg,'Negative recall','#007c76'),((neg+pos)/2,'UAR','#344967')]):
        loc=np.array([2,1,0])+.22*(1-i)
        ax.barh(loc,vals,height=.18,color=color,label=title)
        for v,t in zip(vals,loc):
            ax.text(v+(.14 if v>0 else -.14),t,f'{v:+.2f}',va='center',ha='left' if v>0 else 'right',fontsize=9,color=color)
    ax.set_yticks([2,1,0],['Surgical','N95-style','Dark cloth'])
    ax.set_xlim(-9.5,4.8)
    ax.set_ylim(-.5,2.5)
    ax.set_title(d,weight='bold')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
fig.subplots_adjust(left=.1,right=.99,top=.76,bottom=.2,wspace=.28)
fig.suptitle('How simulated masks change sentiment recall',weight='bold',fontsize=16,y=.98)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.text(.5,.86,'Percentage points vs. clean video with filtered speech and Whisper text held fixed',ha='center')
fig.text(.5,.085,'Mean over three models and three seeds. UAR averages positive and negative recall.',ha='center',fontsize=9)
fig.savefig(root/'figures/polarity.png',dpi=170)
