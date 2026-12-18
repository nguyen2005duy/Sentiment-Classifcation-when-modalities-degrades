"""Marginal paired recall contrasts with common source draws across all conditions."""
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
rng=np.random.default_rng(716)
lines=['# Paired differences in screening recall','',
       'All three log-odds changes minus the comparator in percentage points. The mean gives equal weight to datasets, models, mask styles, ASR settings and seeds. The 4,000 bootstrap draws resample whole source groups separately by corpus and use common weights across every repeated observation. Selections remain fixed. Intervals are exploratory and conditional on fitted models and rankings.','',
       '| Dataset | vs two worst | vs min confidence | vs probability addition |',
       '|---|---:|---:|---:|']
all_stats=[]
def summary(d,x):
    summaries=[]
    for a in x:
        lo,hi=np.percentile(a[1:],[2.5,97.5])
        summaries.append(f'{a[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    lines.append('| '+d+' | '+' | '.join(summaries)+' |')
for d in ['CMU-MOSEI','MELD']:
    obs=[]
    for model in ['TMC','Softmax','EF-TMC']:
        b=np.load(R/f'screen_{model}.npz')
        keep=b['dataset']==d
        if model=='TMC':
            ids=b['sample_id']
            _,g=np.unique(b['source_group'][keep],return_inverse=True)
            n=g.max()+1
            w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=4000)])
        np.testing.assert_array_equal(ids,b['sample_id'])
        y=b['label'][keep]
        for p in b['probabilities'][:,:,keep]:
            for v,t,j in [(1,3,7),(11,3,8),(12,3,9),(1,13,10),(11,13,14),(12,13,15)]:
                q=p[[0,v,2,t]]
                ix=np.flatnonzero((q.argmax(-1)==y).all(0))
                k=int(np.ceil(len(ix)*.05))
                u=q[:,ix,y[ix]].astype(float)
                z=np.log(u/(1-u))
                def add(x):
                    return x[1:].sum(0)-2*x[0]
                scores=[add(z),np.sort(z[1:],axis=0)[:2].sum(0)-z[0],u.min(0),add(u)]
                fail=p[j,ix].argmax(-1)!=y[ix]
                def cluster(a):
                    return np.bincount(g[ix[a]],minlength=n)
                counts=[cluster(fail)]
                for score in scores:
                    chosen=np.argsort(score,kind='stable')[:k]
                    counts.append(cluster(chosen[fail[chosen]]))
                totals=np.array(counts)@w.T
                obs.append(np.divide(100*(totals[1]-totals[2:]),totals[0],out=np.full_like(totals[2:],np.nan),where=totals[0]>0))
    avg=np.mean(obs,axis=0)

    all_stats.append(avg)
valid=np.isfinite(all_stats).all(axis=(0,1))
assert valid[0] and valid.sum()>3900
for d,x in zip(['CMU-MOSEI','MELD'],all_stats):
    summary(d,x[:,valid])
summary('Equal mean',np.mean(all_stats,axis=0)[:,valid])
lines+=['',f'Number of excluded draws: {(~valid).sum()}. Excluded draws had no failures for at least one setting, where recall is undefined.']
(R/'screen_intervals.md').write_text('\n'.join(lines)+'\n')
