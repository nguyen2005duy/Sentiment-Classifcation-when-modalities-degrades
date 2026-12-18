"""Compare untrained ranking rules on six predefined degradation combinations."""
from pathlib import Path
import numpy as np
import csv
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parents[1]/'results'
rows=[]
lines=['# Prioritizing combined tests from isolated tests','',
       'The budget is 5% (rounded up) of labeled clips correct on clean and all three individual tests per seed. The denominator for recall is the number of combined failures among these eligible clips. No ranking uses combined outputs or test-fitted parameters. Precision counts failures per selected test. These are diagnostic metrics, not improved sentiment scores. All single tests must already be available.','',
       'For true-label log odds L, rank ascending by L(V) + L(A) + L(T) − 2L(C). Two worst uses the two smallest single-view log odds minus L(C). Min uses the lowest confidence among C,V,A,T. Prob uses the full additive formula on probability. A random ranking has expected recall near 5%. Intervals for paired recall differences resample source groups 4,000 times holding rankings fixed. They average the three seed differences and are exploratory and unadjusted.','',
       'S1 is the original surgical overlay, S3 is N95-style. All ASR uses filtered speech. Noise adds 5 dB SNR noise to the ASR input only. All combinations reuse the same test clips and models. The original S1 condition informed this follow-up.','']
for model in ['TMC','Softmax','EF-TMC']:
    b=np.load(R/f'screen_{model}.npz')
    assert b['condition'].tolist()==['C','V','A','T','VA','VT','AT','VAT','N95+AT','Dark+AT','VAT+noiseASR','N95','Dark','NoiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']
    assert np.isfinite(b['probabilities']).all()
    lines += ['## '+model,'','| Corpus | Mask | ASR | Mean failures | Min | Prob | Two worst | Log odds | Log odds minus min (pp, 95% CI) | Log odds precision |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in np.unique(b['dataset']):
        keep=b['dataset']==d
        y=b['label'][keep]
        _,g=np.unique(b['source_group'][keep],return_inverse=True)
        n=g.max()+1
        weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
        for mask,v in [('S1',1),('S3',11),('Dark',12)]:
            for transcript,t in [('Filtered',3),('Noise',13)]:
                j={1:7,11:8,12:9}[v] + (3 if v==1 else 6)*(t==13)
                stats=[]
                diffs=[]
                for seed,p in zip(b['seeds'],b['probabilities'][:,:,keep]):
                    singles=p[[0,v,2,t]]
                    ii=np.flatnonzero((singles.argmax(-1)==y).all(0))
                    k=int(np.ceil(.05*len(ii)))
                    u=singles[:,ii,y[ii]].astype(float)
                    z=np.log(np.clip(u,1e-7,1)/np.clip(1-u,1e-7,1))
                    scores={'minimum':u.min(0),'add':u[1:].sum(0)-2*u[0],
                            'two':np.sort(z[1:],axis=0)[:2].sum(0)-z[0],
                            'logit':z[1:].sum(0)-2*z[0]}
                    selected={a:np.argsort(x,kind='stable')[:k] for a,x in scores.items()}
                    fail=p[j,ii].argmax(-1)!=y[ii]
                    assert fail.any()
                    den=weights@np.bincount(g[ii[fail]],minlength=n)
                    boot={}
                    rec=[]
                    for a,ix in selected.items():
                        hits=ii[ix[fail[ix]]]
                        boot[a]=weights@np.bincount(g[hits],minlength=n)/den
                        rec.append(len(hits)/fail.sum())
                        rows.append(dict(dataset=d,model=model,mask=mask,asr=transcript,seed=seed,
                                    method=a,eligible=len(ii),tests=k,hits=len(hits),failures=fail.sum(),
                                    recall=rec[-1],precision=len(hits)/k,ap=average_precision_score(fail,-scores[a])))
                    stats.append([fail.sum(),*rec,rec[-1]-rec[0],len(hits)/k])
                    diffs.append(boot['logit']-boot['minimum'])
                avg=np.mean(stats,axis=0)
                lo,hi=np.nanpercentile(100*np.mean(diffs,axis=0),[2.5,97.5])
                cells=' | '.join(f'{x*100:.1f}%' for x in avg[1:5])
                lines.append(f'| {d} | {mask} | {transcript} | {avg[0]:.1f} | {cells} | {100*avg[5]:+.1f} [{lo:+.1f}, {hi:+.1f}] | {100*avg[6]:.1f}% |')
    lines.append('')
with (R/'screen_stress.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)
(R/'screen_stress.md').write_text('\n'.join(lines)+'\n')
