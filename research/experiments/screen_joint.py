"""Screen labeled clips that pass isolated tests without inspecting the joint prediction."""
from pathlib import Path
import numpy as np
import csv
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parents[1]/'results'
rows=[]
lines=['# Can isolated tests prioritize combined stress tests?', '',
       'On each seed and corpus, retain clips classified correctly on clean (C), vision-only (V), audio-only (A) and text-only (T) tests. Rank those clips by ascending estimated true-label probability. Spend 5% of this eligible set, rounded up, on combined tests. A hit is a wrong VAT prediction. This is a labeled offline audit. No joint outcome is used to compute a score.','',
       'Additive score = p(V) + p(A) + p(T) − 2p(C), a first-order estimate without clipping. Minimum uses the smallest of the four probabilities. Mean averages the three single tests. Logit sum applies the additive formula to log odds. Lower scores indicate higher risk. Recall is the fraction of missed failures captured. Precision is the fraction of selected tests that fail. Each seed is scored separately. Intervals resample source groups with selected sets fixed, averaging paired seed differences. They are conditional on the rankings, exploratory and unadjusted.','',
       '| Corpus | Model | Eligible per seed | Failures per seed | Clean recall | Min recall | Mean recall | Additive recall | Logit sum recall | Additive minus min (pp, 95% CI) | Additive precision |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for model in ['TMC','Softmax','EF-TMC']:
    b=np.load(R/f'factorial_{model}.npz')
    assert list(b['condition'][:8])==['C','V','A','T','VA','VT','AT','VAT']
    for d in np.unique(b['dataset']):
        m=b['dataset']==d
        _,g=np.unique(b['source_group'][m],return_inverse=True)
        n=g.max()+1
        w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
        y=b['label'][m]
        diffs=[]
        for seed,p in zip(b['seeds'],b['probabilities'][:,:,m]):
            ok=p.argmax(-1)==y
            eligible=np.flatnonzero(ok[:4].all(0))
            k=int(np.ceil(.05*len(eligible)))
            u=p[:4,eligible,y[eligible]].astype(float)
            def add(x):
                return x[1:].sum(0)-2*x[0]
            estimates=dict(clean=u[0],minimum=u.min(0),mean=u[1:].mean(0),add=add(u),
                           logit=add(np.log(np.clip(u,1e-7,1)/np.clip(1-u,1e-7,1))))
            selected={a:eligible[np.argsort(v,kind='stable')[:k]] for a,v in estimates.items()}
            fail=ok[:4].all(0)&~ok[7]
            boot={}
            denom=w@np.bincount(g[fail],minlength=n)
            for a,idx in selected.items():
                hits=idx[fail[idx]]
                boot[a]=(w@np.bincount(g[hits],minlength=n))/denom
                rows.append(dict(dataset=d,model=model,seed=seed,method=a,eligible=len(eligible),
                                 failures=fail.sum(),tests=k,hits=len(hits),recall=len(hits)/fail.sum(),
                                 precision=len(hits)/k,ap=average_precision_score(fail[eligible],-estimates[a])))
            diffs.append(boot['add']-boot['minimum'])
        def avg(a,key):
            return np.mean([r[key] for r in rows if r['dataset']==d and r['model']==model and r['method']==a])
        lo,hi=np.nanpercentile(100*np.mean(diffs,axis=0),[2.5,97.5])
        val=100*(avg('add','recall')-avg('minimum','recall'))
        recalls=' | '.join(f"{100*avg(a,'recall'):.1f}%" for a in estimates)
        lines.append(f"| {d} | {model} | {avg('add','eligible'):.0f} | {avg('add','failures'):.1f} | {recalls} | {val:+.1f} [{lo:+.1f}, {hi:+.1f}] | {100*avg('add','precision'):.1f}% |")
with (R/'screen_joint.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)
(R/'screen_joint.md').write_text('\n'.join(lines)+'\n')
