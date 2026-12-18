"""Evaluate unseen compositions using paired source resampling."""
from pathlib import Path
import numpy as np
import csv
from sklearn.metrics import balanced_accuracy_score, f1_score
R=Path(__file__).resolve().parents[1]/'results'
ref=np.load(R/'submission_benchmark.npz')
cells=['C','V','A','T','VA','VT','AT','VAT','N95+AT','Dark+AT','VAT+noiseASR','N95','Dark','NoiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']
views={'Clean':[0],'Singles':[1,2,3],'Pairs':[4,5,6],'Triple':[7],'Other masks':[8,9],'Noisy ASR':[10,14,15]}
methods=['pairs','mixed','full','clean','full_nodrop','clean_nodrop','swap']
metrics=[]
effects=[]
logs=[]
lines=['# Training on pairs and testing on three simultaneous changes','',
'All runs used the final epoch (12), identical optimizer steps and dropout streams, no validation selection, and MOSEI training only. Both passes have shared modality dropout except in the nodrop extension, which retains ordinary network dropout. The swap follow-up replaces dropped text with another training clip’s text on both passes. Active counts refer to retained original modalities. The first pass uses clean inputs before dropout or swapping. The second uses only pairs, a mix of singles and triples, always a triple (full), or clean inputs again. The mixed and pairs arms have exactly matched per-epoch counts for each changed input before dropout.','',
'V = surgical overlay, A = low-pass audio, T = reference replaced by Whisper decoded on filtered audio. Other masks averages N95-style and dark cloth with AT. Noisy ASR averages all three mask styles with A and noisier Whisper text (5 dB SNR). The classifier audio stays filtered. Triple vs clean measures the change in retained UAR, with positive values indicating less loss. The noise contrast subtracts the same three mask conditions with standard Whisper.','',
'All scores are percentages. Gap is clean UAR minus condition UAR. Intervals are exploratory 95% paired source-group percentiles from 4,000 draws, conditional on three fitted seeds. Reported means give equal weight to conditions within each row and to seeds. Positive differences favor the first arm. The noise contrast measures how much extra UAR is preserved on changing the transcript alone.','']
def dump(name,rows):
    with (R/f'composition_{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
for arch in ['TMC','Softmax']:
    files={k:np.load(R/f'composition_{arch}_{k}.npz') for k in methods}
    for k,b in files.items():
        for key in ['sample_id','seeds','dataset','fit_ids','source_group','label']:
            np.testing.assert_array_equal(b[key],ref[key])
        assert b['condition'].tolist()==cells and str(b['model'])==arch and str(b['method'])==k
        p=b['probabilities']
        assert p.shape==(3,16,3126,2) and np.isfinite(p).all() and p.min()>=0
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        assert set(np.unique(b['assigned']))=={'pairs':{3,4,5},'mixed':{0,1,2,6},'full':{6},'clean':{7},'swap':{6}}[k.split('_')[0]]
        assigned=np.array([4,2,1,6,5,3,7,0])[b['assigned']]
        act=b['active']
        assert ((assigned & act)==act).all()
        for i,seed in enumerate(b['seeds']):
            for epoch in range(12):
                counts={'architecture':arch,'arm':k,'seed':seed,'epoch':epoch+1}
                for prefix,z in [('assigned',assigned[i,epoch]),('active',act[i,epoch])]:
                    for j,c in enumerate('TAV'):
                        counts[prefix+c]=np.count_nonzero(z&(1<<j))
                    counts[prefix+'VAT']=np.count_nonzero(z==7)
                logs.append(counts)
    for d in np.unique(ref['dataset']):
        keep=ref['dataset']==d
        y=ref['label'][keep]
        _,g=np.unique(ref['source_group'][keep],return_inverse=True)
        n=g.max()+1
        w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
        den=[w@np.bincount(g[y==k],minlength=n) for k in [0,1]]
        def ci(z):
            draws=[]
            for k in (0,1):
                ix=y==k
                draws.append((w@np.bincount(g[ix],weights=z[ix],minlength=n))/den[k])
            return 50*sum(z[y==k].mean() for k in (0,1)),*np.percentile(50*sum(draws),[2.5,97.5])
        lines+=[f'## {arch} on {d}','','| Condition | Training | UAR | Macro-F1 | Acc-2 | ECE | Gap |','|---|---|---:|---:|---:|---:|---:|']
        correct={}
        for arm,b in files.items():
            p=b['probabilities'][:,:,keep]
            pred=p.argmax(-1)
            ok=pred==y
            correct[arm]=ok.astype(float)
            for i,seed in enumerate(b['seeds']):
                clean=balanced_accuracy_score(y,pred[i,0])
                for j,c in enumerate(cells):
                    q=p[i,j].max(-1).astype(float)
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],q),weights=ok[i,j]-q)).sum()/len(y)
                    uar=balanced_accuracy_score(y,pred[i,j])
                    metrics.append(dict(architecture=arch,dataset=d,arm=arm,seed=seed,condition=c,uar=uar,
                                        macro_f1=f1_score(y,pred[i,j],average='macro'),acc2=ok[i,j].mean(),
                                        ece=ece,gap=clean-uar))
        for view,idx in views.items():
            for arm in methods:
                subset=[r for r in metrics if r['dataset']==d and r['architecture']==arch and r['arm']==arm and cells.index(r['condition']) in idx]
                lines.append(f'| {view} | {arm} | '+' | '.join(f"{100*np.mean([r[k] for r in subset]):.2f}" for k in ['uar','macro_f1','acc2','ece','gap'])+' |')
        lines+=['','| UAR difference (points) | Pairs − mixed | Pairs − full | Mixed − full | Full − clean | Swap − full |','|---|---:|---:|---:|---:|---:|']
        for view,idx in list(views.items())+[('Noise contrast',[10,14,15]),('Triple vs clean',[7])]+[(c,[j]) for j,c in enumerate(cells)]:
            row=[view]
            for a,b in [('pairs','mixed'),('pairs','full'),('mixed','full'),('full','clean'),('swap','full')]:
                z=correct[a]-correct[b]
                v=z[:,idx].mean(1)
                if view=='Noise contrast':
                    v-=z[:,[7,8,9]].mean(1)
                if view=='Triple vs clean':
                    v-=z[:,0]
                avg,lo,hi=ci(v.mean(0))
                seeds=50*sum(v[:,y==k].mean(1) for k in (0,1))
                effects.append(dict(architecture=arch,dataset=d,view=view,a=a,b=b,delta=avg,lo=lo,hi=hi,
                                    **{f'seed_{s}':t for s,t in zip(ref['seeds'],seeds)}))
                row.append(f'{avg:+.2f} [{lo:+.2f}, {hi:+.2f}]')
            if view in views or view in ('Noise contrast','Triple vs clean'):
                lines.append('| '+' | '.join(row)+' |')
        lines+=['','### Exploratory 2 × 2 training ablation','',
                'Dropout means random removal of entire input modalities. Corruption means using VAT on the second pass rather than a clean repeat. Each main effect averages its two matched contrasts. Interaction is the dropout benefit with VAT minus its benefit with clean repeats.','',
                '| View | Dropout main effect | Corruption main effect | Interaction | Dropout given VAT | Dropout given clean |',
                '|---|---:|---:|---:|---:|---:|']
        f,c,fn,cn=[correct[k] for k in ('full','clean','full_nodrop','clean_nodrop')]
        contrasts={'dropout':((f-fn)+(c-cn))/2,'corruption':((f-c)+(fn-cn))/2,
                   'interaction':(f-fn)-(c-cn),'dropout VAT':f-fn,'dropout clean':c-cn,
                   'corruption no dropout':fn-cn}
        for view,idx in list(views.items())+[('Noise contrast',[10,14,15]),('Triple vs clean',[7])]+[(c,[j]) for j,c in enumerate(cells)]:
            row=[view]
            for name,z in contrasts.items():
                v=z[:,idx].mean(1)
                if view=='Noise contrast':
                    v-=z[:,[7,8,9]].mean(1)
                if view=='Triple vs clean':
                    v-=z[:,0]
                avg,lo,hi=ci(v.mean(0))
                seeds=50*sum(v[:,y==k].mean(1) for k in (0,1))
                effects.append(dict(architecture=arch,dataset=d,view=view,a=name,b='effect',delta=avg,lo=lo,hi=hi,
                                    **{f'seed_{s}':t for s,t in zip(ref['seeds'],seeds)}))
                row.append(f'{avg:+.2f} [{lo:+.2f}, {hi:+.2f}]')
            if view in views or view in ('Noise contrast','Triple vs clean'):
                lines.append('| '+' | '.join(row[:-1])+' |')
        lines.append('')
dump('metrics',metrics)
dump('contrasts',effects)
dump('exposure',logs)
(R/'composition.md').write_text('\n'.join(lines)+'\n')
