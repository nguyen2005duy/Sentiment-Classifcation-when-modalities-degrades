"""Paired classification outcomes under single and combined degradation."""
from pathlib import Path
import numpy as np
import csv
from sklearn.metrics import f1_score, balanced_accuracy_score

R=Path(__file__).resolve().parents[1]/'results'
base=np.load(R/'screen_TMC.npz')
files={tag:np.load(R/f'schedule_{tag}.npz') for tag in ('paired','balanced','shuffle','random','adaptive')}
cells=list(base['condition'])
assert cells==['C','V','A','T','VA','VT','AT','VAT','N95+AT','Dark+AT','VAT+noiseASR',
               'N95','Dark','NoiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']
groups={'Clean':[0],'Single':[1,2,3],'Pairs':[4,5,6],'All three':[7],
        'Unseen single':[11,12,13],'Unseen combined':[8,9,10,14,15]}
rows=[]
comparisons=[]
lines=['# Modality degradation schedules for robust sentiment recognition','',
       'TMC, seeds 42–44, 12 epochs. Each update uses clean and second views, both subject to the same modality dropout. Paired always assigns all three changes. Balanced rotates through all seven nonempty subsets per clip in seven epochs. Shuffle randomizes the assignments across clips while matching the balanced counts each epoch. Random independently samples each subset with probability 1/7. Adaptive mixes 50% uniform with 50% proportional to the previous epoch mean excess negative log likelihood over clean for each subset, clipped at zero. Only training batches inform it. Epochs use MOSEI development UAR for selection. No MELD data enters fitting or selection.','',
       'V uses a synthetic surgical overlay, A uses 3.2 kHz low-pass audio, T substitutes Whisper transcripts from filtered speech for reference text. C denotes clean. The noise stress adds 5 dB SNR noise to the ASR input only. Unseen means excluded from training, not first use of the test set. Unseen single averages N95-style, dark cloth and noisy transcripts separately. Unseen combined averages both mask substitutions with AT, VAT with noisy transcripts and both mask substitutions with noisy transcripts and filtered audio.','',
       'Metrics are percentages, averaged equally across seeds and the named conditions. Δ is UAR change in percentage points. Intervals use 4,000 paired source-group bootstrap draws conditional on fitted models. They are exploratory and unadjusted. Gap is clean UAR minus degraded UAR. A smaller gap can result from lower clean UAR.','']
for name,b in files.items():
    for k in ('seeds','condition','source_group','label','dataset','sample_id'):
        np.testing.assert_array_equal(b[k],base[k])
    p=b['probabilities']
    assert p.shape==(3,16,3126,2) and np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
np.testing.assert_allclose(files['paired']['probabilities'],base['probabilities'],atol=1e-4,rtol=1e-4)
lines+=['## Training exposure','',
        'Each model saw 6,478 fit clips per epoch. Unique subsets count per-clip assignments before dropout. Effective changes count modalities actually retained after dropout. Epochs are the selected checkpoints by seed.','',
        '| Schedule | Epochs | Distinct subsets at checkpoint | Distinct subsets after 12 epochs | All three assigned (%) | All three retained (%) |',
        '|---|---|---:|---:|---:|---:|']
exposure=[]
for name,b in files.items():
    np.testing.assert_array_equal(b['fit_ids'],np.load(R/'submission_benchmark.npz')['fit_ids'])
    assigned=b['assigned']
    active=b['active']
    assert assigned.shape==active.shape==(3,12,6478) and assigned.min()>=0 and assigned.max()<=6
    bits=np.array([4,2,1,6,5,3,7])
    assert np.all((active & bits[assigned])==active)
    selected=b['validation'].argmax(1)+1
    def distinct(a):
        return 1+(np.diff(np.sort(a,axis=0),axis=0)!=0).sum(0)
    for i,seed in enumerate(b['seeds']):
        for e,x in enumerate(assigned[i]):
            counts=np.bincount(x,minlength=7)
            if name in ('balanced','shuffle'):
                assert counts.max()-counts.min()<=1
                np.testing.assert_array_equal(counts,np.bincount(files['balanced']['assigned'][i,e],minlength=7))
            exposure.append(dict(model=name,seed=seed,epoch=e+1,selected_epoch=selected[i],
                                 **dict(zip(cells[1:8],counts)),**{'retained_'+k:int(((active[i,e]&bit)!=0).sum()) for k,bit in zip('VAT',[4,2,1])}))
        if name=='balanced':
            assert (distinct(assigned[i,:7])==7).all()
    at=np.mean([distinct(x[:e]).mean() for x,e in zip(assigned,selected)])
    full=np.mean([distinct(x).mean() for x in assigned])
    epochs=', '.join(map(str,selected))
    lines.append(f'| {name} | {epochs} | {at:.2f} | {full:.2f} | {100*(assigned==6).mean():.2f} | {100*(active==7).mean():.2f} |')
lines.append('')
for d in np.unique(base['dataset']):
    m=base['dataset']==d
    y=base['label'][m]
    _,g=np.unique(base['source_group'][m],return_inverse=True)
    n=g.max()+1
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
    den=[w@np.bincount(g[y==k],minlength=n) for k in (0,1)]
    def contrast(z):
        draws=[]
        for k in (0,1):
            idx=y==k
            draws.append((w@np.bincount(g[idx],weights=z[idx],minlength=n))/den[k])
        return 50*sum(z[y==k].mean() for k in (0,1)),*np.percentile(50*sum(draws),[2.5,97.5])
    def label(triple):
        a,b,c=triple
        return f'{a:+.2f} [{b:+.2f}, {c:+.2f}]'
    correct={}
    for name,b in files.items():
        p=b['probabilities'][:,:,m]
        ok=p.argmax(-1)==y
        correct[name]=ok.mean(0)
        for i,seed in enumerate(b['seeds']):
            clean=balanced_accuracy_score(y,p[i,0].argmax(1))
            for j,c in enumerate(cells):
                z=p[i,j]
                pred=z.argmax(1)
                conf=z.max(1).astype(float)
                bins=np.searchsorted(np.linspace(0,1,11)[1:],conf)
                ece=np.abs(np.bincount(bins,weights=ok[i,j]-conf)).sum()/len(y)
                uar=balanced_accuracy_score(y,pred)
                rows.append(dict(dataset=d,model=name,seed=seed,condition=c,uar=uar,
                        macro_f1=f1_score(y,pred,average='macro'),acc2=ok[i,j].mean(),ece=ece,
                        clean_gap=clean-uar))
    lines += [f'## {d} ({len(y)} clips, {n} groups)','',
              '| View | Training | UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ UAR vs paired (95% CI) |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    detail=[]
    for view,indices in list(groups.items())+[(c,[i]) for i,c in enumerate(cells)]:
        def delta(a,b):
            return contrast((correct[a][indices]-correct[b][indices]).mean(0))
        for name in files:
            subset=[r for r in rows if r['dataset']==d and r['model']==name and cells.index(r['condition']) in indices]
            values=' | '.join(f"{100*np.mean([r[k] for r in subset]):.2f}" for k in ('uar','macro_f1','acc2','ece','clean_gap'))
            if view in groups:
                lines.append(f'| {view} | {name} | {values} | '+label(delta(name,'paired'))+' |')
        for method in ['balanced','adaptive','shuffle','random']:
            for control in files:
                if method==control:
                    continue
                triple=delta(method,control)
                comparisons.append(dict(dataset=d,view=view,method=method,control=control,uar_delta=triple[0],lo=triple[1],hi=triple[2]))
        detail.append(f'| {view} | '+ ' | '.join(label(delta('balanced',x)) for x in ['paired','shuffle','random','adaptive'])+' |')
    lines+=['','### Balanced UAR differences in points','',
            '| View | vs paired | vs shuffle | vs random | vs adaptive |','|---|---:|---:|---:|---:|',*detail,'']
for stem,records in [('schedule_metrics',rows),('schedule_contrasts',comparisons),('schedule_exposure',exposure)]:
    with (R/f'{stem}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
(R/'schedule.md').write_text('\n'.join(lines)+'\n')
