"""Compare fixed-budget losses. Resample groups jointly across methods and views."""
from pathlib import Path
import numpy as np
import csv
from sklearn.metrics import f1_score, balanced_accuracy_score
R=Path(__file__).resolve().parents[1]/'results'
base=np.load(R/'factorial_TMC.npz')
files={'base':base,**{tag:np.load(R/f'mining_{tag}.npz') for tag in ('isolated','clean','hard')}}
cells=list(base['condition'])
assert cells[:8]==['C','V','A','T','VA','VT','AT','VAT']
rows=[]
lines=['# Joint-degradation training pilot','',
       'TMC, seeds 42–44. The standard model already trains on clean and combined views. All additional losses start in epoch 2. Select the top floor(batch size / 20) training examples in each batch, using the true-label probability p with dropout off. Add 0.05 times their mean negative log p(VAT) to the usual objective. The isolated score is min(p(C), p(V), p(A), p(T)) − p(VAT). The clean control uses p(C) − p(VAT). The hard control uses −p(VAT). All three compute the same views and spend the same number of additional gradient examples. The method leaves inference unchanged.','',
       'Training diagnostics across all epochs after warm-up and seeds count selections, including repeated clips.','',
       '| Ranking | Selections | Correct on clean and every single | Also wrong on VAT |',
       '|---|---:|---:|---:|']
for name,b in files.items():
    for k in ['seeds','condition','source_group','label','dataset','sample_id']:
        np.testing.assert_array_equal(b[k],base[k])
    p=b['probabilities']
    assert p.shape==base['probabilities'].shape and np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
    if name!='base':
        count=b['diagnostics']
        np.testing.assert_array_equal(count[:,:,:2],files['isolated']['diagnostics'][:,:,:2])
        lines.append('| '+name+' | '+' | '.join(map(str,count[:,:,1:].sum((0,1))))+' |')
lines+=['','Values in percent. Changes in UAR and failure rates are percentage points with unadjusted 95% intervals from 4,000 paired source-group resamples. Seeds are averaged within clip. A joint failure is correct on C and wrong on VAT. A missed failure also passes every single. Both rates use all clips as denominator. Conditional shares use joint failures as denominator. A reduction in missed failures alone can also reflect worse isolated performance.','']
def ci(pair):
    v,b=pair
    l,h=np.percentile(b,[2.5,97.5])
    return f'{100*v:+.2f} [{100*l:+.2f}, {100*h:+.2f}]'
for d in np.unique(base['dataset']):
    m=base['dataset']==d
    y=base['label'][m]
    _,g=np.unique(base['source_group'][m],return_inverse=True)
    n=g.max()+1
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
    def bootstrap(z,balanced=False):
        subsets=[y==0,y==1] if balanced else [np.ones(len(y),bool)]
        estimates=[]
        for k in subsets:
            den=w@np.bincount(g[k],minlength=n)
            estimates.append((w@np.bincount(g[k],weights=z[k],minlength=n))/den)
        return np.mean([z[k].mean() for k in subsets]),np.mean(estimates,axis=0)
    correct={}
    failure={}
    missed={}
    for name,b in files.items():
        p=b['probabilities'][:,:,m]
        ok=p.argmax(-1)==y
        correct[name]=ok.mean(0)
        fail=ok[:,0]&~ok[:,7]
        hidden=fail&ok[:,1:4].all(1)
        failure[name]=fail.mean(0)
        missed[name]=hidden.mean(0)
        for i,seed in enumerate(b['seeds']):
            scores=[]
            for j,c in enumerate(cells):
                z=p[i,j]
                pred=z.argmax(1)
                conf=z.max(1).astype(float)
                bins=np.searchsorted(np.linspace(0,1,11)[1:],conf)
                ece=np.abs(np.bincount(bins,weights=ok[i,j]-conf)).sum()/len(y)
                uar=balanced_accuracy_score(y,pred)
                scores.append(uar)
                rows.append(dict(dataset=d,model=name,seed=seed,condition=c,uar=uar,
                        macro_f1=f1_score(y,pred,average='macro'),acc2=ok[i,j].mean(),ece=ece,
                        uar_minus_clean=uar-scores[0],vat_failures=fail[i].sum(),missed=hidden[i].sum()))
    lines += [f'## {d}','', '| Ranking | Input | UAR | Macro-F1 | Acc-2 | ECE | Δ UAR vs base |',
              '|---|---|---:|---:|---:|---:|---:|']
    for j in [0,7,8,9,10]:
        for name in files:
            subset=[r for r in rows if r['dataset']==d and r['model']==name and r['condition']==cells[j]]
            values=' | '.join(f"{100*np.mean([r[k] for r in subset]):.2f}" for k in ('uar','macro_f1','acc2','ece'))
            diff=ci(bootstrap(correct[name][j]-correct['base'][j],True))
            lines.append(f'| {name} | {cells[j]} | {values} | {diff} |')
    lines+=['','| Ranking | Joint failures | Missed failures | Missed share | Δ missed rate vs base |',
            '|---|---:|---:|---:|---:|']
    for name in files:
        f,h=failure[name].mean(),missed[name].mean()
        diff=ci(bootstrap(missed[name]-missed['base']))
        lines.append(f'| {name} | {100*f:.2f} | {100*h:.2f} | {100*h/f:.1f} | {diff} |')
    for control in ['hard','clean']:
        diff=ci(bootstrap(correct['isolated'][7]-correct[control][7],True))
        lines+=['',f'VAT UAR for isolated minus {control} was {diff} points.']
    lines.append('')
with (R/'mining_metrics.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)
(R/'mining.md').write_text('\n'.join(lines)+'\n')
