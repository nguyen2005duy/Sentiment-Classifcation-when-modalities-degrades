"""Write cross-dataset results from the saved paired replay and training runs."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
R=root/'results'
def read(k):return pd.read_csv(R/f'drift_{k}.csv')
g=read('geometry');f=read('frozen');e=read('probe_effects');guard=read('mosi_clean')
full=read('metrics')
names=['CMU-MOSEI','MELD','CMU-MOSI']
colors=['#a33f24','#14698a','#157462']
fig,axs=plt.subplots(1,2,figsize=(10,4.6),sharey=True)
lines=['# Does the type of background noise change predicted sentiment?','',
'At the same 5 dB signal-to-noise ratio, switching the direct acoustic input from white noise to a mixture of four source videos increased the frequency of positive sentiment predictions on all three corpora. The reference transcript here comes from unperturbed speech. The masked video, transcript and classifier stay fixed. We give equal weight to both true classes. This is a change in predictions, not a change in accuracy.','',
'![Acoustic direction and paired controls](../figures/drift.png)','',
'## Isolating a single acoustic direction','',
'Compute the mean difference in HuBERT features between two noise types on 256 MOSEI training clips. Normalize the vector. The median cosine similarity over 200 half-splits by target video was %.3f. Each projected difference pointed in the same direction on all 384 evaluation clips. The training and evaluation mixtures drew background material from the same fit pool. All results are exploratory.'%read('source_halves').cosine.median(),'',
'For a frozen model, swap only the component on this direction between each pair of features. The removal column is the residual shift when the competing-speech feature receives the white-noise component. The addition column starts from white noise and replaces its component with the competing-speech value. Both comparisons require two versions of the same utterance.','',
'| Corpus | Original shift | After removal | Addition alone | Retrained shift |','|---|---:|---:|---:|---:|']
def label(v):return f'{v.delta:+.2f} [{v.low:+.2f}, {v.high:+.2f}]'
for j,d in enumerate(names):
    sub=f[(f.dataset==d)&(f.metric=='positive decisions')].set_index('effect')
    ds=e[(e.dataset==d)&(e.control=='base')].set_index(['metric','method'])
    a,b,c=[sub.loc[k] for k in ['observed','remove component','add component']]
    r=ds.loc['drift','contrast']
    lines.append(f'| {d} | {label(a)} | {label(b)} | {label(c)} | {a.delta+r.delta:+.2f} |')
    for k,(row,name) in enumerate(zip([a,b,c],['Original shift','After removal','Addition alone'])):
        ax=axs[0];y=j+(k-1)*.23
        ax.plot([row.low,row.high],[y,y],color=colors[k],lw=1.8)
        ax.scatter(row.delta,y,s=38,c=colors[k],zorder=3,label=name if j==0 else None)
    for k,(key,name) in enumerate([('drift','Drift change'),('joint','Joint UAR change')]):
        row=ds.loc[key,'contrast']
        ax=axs[1];y=j+(k-.5)*.26
        ax.plot([row.low,row.high],[y,y],color=colors[k],lw=1.8)
        ax.scatter(row.delta,y,s=38,c=colors[k],zorder=3,label=name if j==0 else None)
for i,ax in enumerate(axs):
    ax.set_yticks(range(3),names);ax.set_ylim(2.5,-.5)
    ax.axvline(0,color='#7c898f',lw=1);ax.grid(axis='x',alpha=.2)
    ax.spines[['top','left','right']].set_visible(False)
    ax.set_title(['Frozen model · paired intervention','Retraining · change vs baseline'][i],fontsize=12)
    ax.set_xlabel('Percentage points')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,fontsize=8.5,ncol=2)
fig.tight_layout();fig.savefig(root/'figures/drift.png',dpi=185,bbox_inches='tight')
lines+=['','## Single-input training comparison','',
'Project the direction out of all acoustic features and retrain the paired model. The transform is absorbed into the first layer. No noise label or extra recording is needed at inference. Below, a negative change in the drift column represents a shift toward fewer positive predictions under competing speech relative to the baseline difference. A positive UAR change is better. Joint UAR averages both noise types with the same corrupted waveform entering HuBERT and Whisper. Clean scores use reference text and all available clean test clips.','',
'| Corpus | Drift change | Joint UAR change | Clean UAR change |','|---|---:|---:|---:|']
for d in names:
    sub=e[(e.dataset==d)&(e.method=='contrast')&(e.control=='base')].set_index('metric')
    x=guard if d=='CMU-MOSI' else full[(full.dataset==d)&(full.condition=='C')]
    scores=x.groupby('method').uar.mean()
    lines.append(f"| {d} | {label(sub.loc['drift'])} | {label(sub.loc['joint'])} | {scores.contrast-scores.base:+.2f} |")
lines+=['','The intervals resample source videos or dialogues and six training seeds 8,000 times, with both architectures retained. Each corpus contributes 128 examples for matched noise comparisons. The same observations motivated this intervention. Confidence intervals condition on the chosen mixtures and are unadjusted for multiple testing.','',
'[Full controls](../results/drift_probe.md) · [Archive checks](../results/drift.md) · [Acoustic geometry](../results/drift_geometry.csv) · [Frozen intervention](../results/drift_frozen.csv) · [Class breakdown](../results/drift_probe_effects.csv) · [Protocol](../experiments/drift_protocol.md)']
(root/'findings/acoustic_direction.md').write_text('\n'.join(lines)+'\n')
