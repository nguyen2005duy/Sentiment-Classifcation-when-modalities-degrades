"""Matched factorial effects with corpus-specific source resampling."""
from pathlib import Path
import csv
import numpy as np

R = Path(__file__).resolve().parents[1]/'results'
models = ['TMC','Softmax','EF-TMC','TMC_global','TMC_class']
archive = np.load(R/'submission_benchmark.npz')
data = []
for model in models:
    b=np.load(R/f'factorial_{model}.npz')
    for k in ('sample_id','label','dataset','source_group','seeds'):
        np.testing.assert_array_equal(b[k],archive[k])
    assert str(b['model'])==model
    cells=b['condition'].tolist()
    assert cells==['C','V','A','T','VA','VT','AT','VAT','N95+AT','Dark+AT','VAT+noiseASR']
    p=b['probabilities']
    assert p.shape==(3,11,len(b['label']),2) and np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
    data.append(p)
data=np.stack(data)
out=['# Multimodal degradation experiment','',
'Each clip has eight input combinations. C uses clean video, original audio and reference text. V adds a synthetic surgical overlay, A replaces the audio features with 3.2 kHz low-pass HuBERT features, and T replaces the reference transcript with Whisper decoded on filtered audio. T therefore includes ordinary ASR errors. Crossing A and T changes classifier inputs independently using cached features. The noise stress changes the ASR input only (+5 dB SNR).','',
'The first three models reproduce the manuscript predictions in all nine overlapping conditions. The main tables average metrics over these models and three seeds, with each clip paired across views. All changes use percentage points. Intervals are exploratory, unadjusted 95% percentiles from 4,000 source-group draws per corpus, conditional on these fits. The same test sets informed previous hypotheses.','',
'The TMC pilots add a unit-weight squared mean change in positive probability from C to VAT, with the clean output detached. Global uses the whole batch. Class averages the two within-label squared means. Both retain the original paired feature loss and shared modality dropout. All runs use MOSEI training only and select epochs on MOSEI development UAR. No penalty weight search.','']
rows=[]
def metrics(y,q):
    hat=q.argmax(-1)
    acc=hat==y
    conf=q.max(-1).astype(float)
    bins=np.searchsorted(np.linspace(0,1,11)[1:],conf)
    ece=np.abs(np.bincount(bins,weights=acc-conf)).sum()/len(y)
    rec=[acc[y==c].mean() for c in (0,1)]
    f1=np.mean([2*((hat==c)&(y==c)).sum()/((hat==c).sum()+(y==c).sum()) for c in (0,1)])
    return dict(uar=np.mean(rec),macro_f1=f1,acc2=acc.mean(),ece=ece,neg_recall=rec[0],pos_recall=rec[1],p_pos=q[:,1].mean())

def interval(z):
    a,l,h=z[0],*np.percentile(z[1:],[2.5,97.5])
    return f'{a:+.2f} [{l:+.2f}, {h:+.2f}]'

for ds in np.unique(b['dataset']):
    mask=b['dataset']==ds
    y=b['label'][mask]
    q=data[:,:,:,mask,:]
    hat=q.argmax(-1)
    corr=(hat==y).astype(float)
    _,g=np.unique(b['source_group'][mask],return_inverse=True)
    n=g.max()+1
    w=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000)])
    def boot(delta,k=None):
        idx=np.ones(len(y),bool) if k is None else y==k
        return 100*(w@np.bincount(g,weights=delta*idx,minlength=n))/(w@np.bincount(g,weights=idx,minlength=n))
    def uar(z):
        return (boot(z,0)+boot(z,1))/2
    for m,name in enumerate(models):
        for i,seed in enumerate(b['seeds']):
            base=metrics(y,q[m,i,0])
            for j,c in enumerate(cells):
                met=metrics(y,q[m,i,j])
                rows.append(dict(dataset=ds,model=name,seed=seed,condition=c,**met,
                                 uar_minus_clean=met['uar']-base['uar'],flips=(hat[m,i,j]!=hat[m,i,0]).mean()))
    def means(names,c):
        selected=[r for r in rows if r['dataset']==ds and r['model'] in names and r['condition']==c]
        return ' | '.join(f"{100*np.mean([r[k] for r in selected]):.2f}" for k in ('uar','macro_f1','acc2','ece','flips'))
    out += [f'## {ds} ({len(y)} clips, {n} groups)','',
            '| Input | UAR | Macro-F1 | Acc-2 | ECE | Flips vs C | Δ UAR vs C |',
            '|---|---:|---:|---:|---:|---:|---:|']
    correct=corr[:3].mean((0,1))
    for j,c in enumerate(cells):
        out.append(f'| {c} | '+means(models[:3],c)+' | '+interval(uar(correct[j]-correct[0]))+' |')
    out+=['','Marginal changes average over all four settings of the other inputs. Recall is measured within each true class.','',
          '| Change | Δ UAR | Δ positive recall | Δ negative recall | Δ P(positive) |',
          '|---|---:|---:|---:|---:|']
    for f in 'VAT':
        a=[j for j,c in enumerate(cells[:8]) if f in c]
        h=[j for j in range(8) if j not in a]
        d=correct[a].mean(0)-correct[h].mean(0)
        prob=q[:3,:,:8,:,1].astype(float).mean((0,1))
        out.append(f'| {f} | '+' | '.join(map(interval,[uar(d),boot(d,1),boot(d,0),boot(prob[a].mean(0)-prob[h].mean(0))]))+' |')
    out+=['','Interactions use UAR loss (C minus condition). Positive means extra loss. Pair terms hold the third factor clean. Total excess compares VAT loss to the sum of the three single losses.','',
          '| Excess loss | Average (95% CI) | TMC | Softmax | EF-TMC |','|---|---:|---:|---:|---:|']
    loss={c:corr[:3,:,0]-corr[:3,:,j] for j,c in enumerate(cells[:8])}
    terms={k:loss[k]-loss[k[0]]-loss[k[1]] for k in ('VA','VT','AT')}
    total=loss['VAT']-sum(loss[k] for k in 'VAT')
    terms['Three-way']=total-sum(terms.values())
    terms['Total excess']=total
    for k,z in terms.items():
        out.append(f'| {k} | '+interval(uar(z.mean((0,1))))+' | '+' | '.join(f'{uar(t.mean(0))[0]:+.2f}' for t in z)+' |')
    out+=['','### Which joint failures do isolated tests miss?','',
          'Denominator is the count of clean-correct predictions that become wrong under VAT. A missed failure stays correct under V, A and T separately. The final column also requires correctness on VA, VT and AT. Counts pool clip predictions across seeds within a model. Intervals resample whole source groups.','',
          '| Model | VAT failures | Missed by singles (%) | Missed by singles and pairs (%) |',
          '|---|---:|---:|---:|']
    for m in range(3):
        ok=corr[m].astype(bool)
        fail=ok[:,0]&~ok[:,7]
        rates=[]
        for stop in [4,7]:
            hidden=fail&ok[:,1:stop].all(1)
            rates.append(interval(100*boot(hidden.mean(0))/boot(fail.mean(0))))
        out.append(f'| {models[m]} | {fail.sum()} | '+ ' | '.join(rates)+' |')
    out+=['','A joint failure may arise from several small additive changes crossing the decision threshold. These rates do not establish a nonlinear interaction.']
    out+=['','### TMC training comparison','',
          '| Variant | Input | UAR | Macro-F1 | Acc-2 | ECE | Flips vs own C | Δ UAR vs standard TMC at same input |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for j in [0,7,8,9,10]:
        for m in [0,3,4]:
            out.append(f'| {models[m]} | {cells[j]} | '+means([models[m]],cells[j])+' | '+interval(uar((corr[m,:,j]-corr[0,:,j]).mean(0)))+' |')
    out.append('')
with (R/'factorial_metrics.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(R/'factorial.md').write_text('\n'.join(out)+'\n')
