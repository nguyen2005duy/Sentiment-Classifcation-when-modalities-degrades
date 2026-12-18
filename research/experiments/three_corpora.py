"""Source and seed uncertainty with cap sensitivity across datasets. No pooled test data."""
import numpy as np,pandas as pd,matplotlib
from pathlib import Path
from sklearn.metrics import roc_auc_score
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R.parent.parent/'experiments/shared_speech/projected.npz')
m=np.load(R/'mosi_transfer.npz')
archs=['TMC','Softmax']
dsets=['CMU-MOSEI','MELD','CMU-MOSI']
rows=[]
def probe(arch,seed,method,condition):
    src='shared' if method=='base' else 'channel_probe'
    with np.load(R/f'{src}_runs'/f'{arch}_{seed}_{method}.npz') as f:
        np.testing.assert_array_equal(f['ids'],z['ids'][:256])
        p=f['p'][1]
        return np.stack([p[j if condition!='text' else 0,j if condition!='audio' else 0] for j in [1,2]])
for d in dsets:
    if d=='CMU-MOSI':
        audit=pd.read_csv(R/'mosi_audit.csv')
        np.testing.assert_array_equal(audit.sample_id,m['sample_id'])
        y=m['label'];src=m['source']
        def preds(method,c):
            return m['probabilities'][:,:,list(m['method']).index(method),list(m['condition']).index(c)][:,:,None]
    else:
        mask=z['dataset'][:256]==d
        audit=pd.read_csv(R/'shared_audit.csv').iloc[:256][mask]
        np.testing.assert_array_equal(audit.sample_id,z['ids'][:256][mask])
        y=z['label'][:256][mask];src=z['source'][:256][mask]
        def preds(method,c):
            return np.stack([[probe(a,s,method,c) for s in range(42,48)] for a in archs])[:,:,:,mask]
    for contrast,l,r in [('extra transcript loss',('base','audio'),('base','text')),('audio filter',('a','joint'),('base','joint'))]:
        p=preds(*l);q=preds(*r)
        delta=100*((p.argmax(-1)==y).astype(float)-(q.argmax(-1)==y)).mean(2)
        for subset,ix in [('all',np.ones(len(y),bool)),('below cap',audit.samples.to_numpy()<160000)]:
            labels=y[ix];groups,g=np.unique(src[ix],return_inverse=True);n=len(groups)
            gen=np.random.default_rng(1027)
            w=gen.multinomial(n,np.ones(n)/n,8000).astype(float)
            u=gen.multinomial(6,np.ones(6)/6,8000)/6
            den=[w@np.bincount(g[labels==c],minlength=n) for c in [0,1]]
            assert all((a>0).all() for a in den)
            for arch,sl in [('both',slice(None)),('TMC',slice(1)),('Softmax',slice(1,2))]:
                changes=delta[sl].mean(0)[:,ix]
                estimates=[];draws=[]
                for c in [0,1]:
                    sel=labels==c
                    estimates.append(changes[:,sel].mean(1))
                    h=np.stack([np.bincount(g[sel],weights=a[sel],minlength=n) for a in changes])
                    draws.append(((w@h.T)*u).sum(1)/den[c])
                auc_delta=100*np.mean([roc_auc_score(labels,a[ix])-roc_auc_score(labels,b[ix]) for a,b in zip(
                     p[sl,...,1].reshape(-1,len(y)),q[sl,...,1].reshape(-1,len(y)))])
                for metric,est,draw in zip(['negative','positive','UAR'],estimates+[np.mean(estimates,0)],draws+[np.mean(draws,0)]):
                    lo,hi=np.percentile(draw,[2.5,97.5])
                    rows.append(dict(dataset=d,contrast=contrast,subset=subset,n=len(labels),sources=n,arch=arch,metric=metric,
                                     delta=est.mean(),low=lo,high=hi,positive_seeds=int((est>0).sum()),auc_delta=auc_delta))
df=pd.DataFrame(rows)
df.to_csv(R/'three_corpora.csv',index=False)
both=df[(df.arch=='both')&(df.metric=='UAR')]
print(both.round(3).to_string(index=False))
fig,axs=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
for ax,(c,title) in zip(axs,[('extra transcript loss','Extra loss from transcript noise'),('audio filter','Effect of the audio filter')]):
    for j,d in enumerate(dsets):
        for k,(v,col) in enumerate([('all','#145b85'),('below cap','#d17a38')]):
            r=both[(both.contrast==c)&(both.dataset==d)&(both.subset==v)].iloc[0]
            y=j+.25*(k-.5)
            ax.plot([r.low,r.high],[y,y],color=col,lw=2)
            ax.scatter(r.delta,y,color=col,s=40,label=['All clips','Below 10 seconds'][k] if not j else None,zorder=3)
    ax.set_yticks(range(3),dsets);ax.set_title(title);ax.set_ylim(2.5,-.5)
    ax.axvline(0,color='#79818c',lw=1);ax.grid(axis='x',alpha=.25)
    ax.spines[['left','top','right']].set_visible(False)
    ax.set_xlabel('UAR points · 95% seed and source intervals')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=[0,.12,1,1]);fig.savefig(R.parent/'figures/three_corpora.png',dpi=190,bbox_inches='tight')
