"""Paired source-group evaluation of noise filters and controls."""
from pathlib import Path
import csv
import numpy as np
from sklearn.metrics import balanced_accuracy_score,f1_score
R=Path(__file__).resolve().parents[1]/'results'
import sys
exact='--exact' in sys.argv
name='exact' if exact else 'noise'
main='both' if exact else 'protected'
methods=['base','plain','protected','mid','both','shuffled'] if exact else ['base','plain','protected','permuted','mean']
archs=['TMC','Softmax']
reference=np.load(R/'submission_benchmark.npz')
cells=['C','V','A','T','VA','VT','AT','VAT','N95+AT','Dark+AT','VAT+noiseASR','N95','Dark','NoiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']
views={'Clean':[0],'Singles':[1,2,3],'Pairs':[4,5,6],'Triple':[7],'Unseen masks':[8,9],'Noisy ASR':[10,14,15]}
probs={}
metrics=[]
effects=[]
summary=[]
lines=['# Does suppressing degradation preserve sentiment?', '',
       'The [training protocol](../experiments/noise_protocol.md) defines each method. Results use three seeds per architecture and 4,000 matched source bootstrap draws. Clean uses reference text. Triple uses filtered audio, its Whisper transcript and a surgical mask overlay. Noisy ASR averages three overlays with filtered classifier audio and Whisper text decoded from filtered speech plus 5 dB noise. This condition changes the transcript only relative to filtered speech at each mask. Metrics are percentages and gaps are clean minus degraded UAR in points. Intervals hold the trained models fixed. These comparisons are exploratory.', '']
for arch in archs:
    old=np.load(R/f'composition_{arch}_full.npz')
    for method in methods:
        runs=[]
        for seed in range(42,45):
            with np.load(R/('directional_runs' if method=='base' else 'exact_runs' if method in ['mid','both','shuffled'] else 'noise_runs')/f'{arch}_{seed}_{method}.npz') as b:
                np.testing.assert_array_equal(b['sample_id'],reference['sample_id'])
                assert list(b['condition'])==cells and str(b['arch'])==arch and str(b['method'])==method and int(b['seed'])==seed
                p=b['probabilities']
                assert p.shape==(16,3126,2) and np.isfinite(p).all() and p.min()>=0
                np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
                if method=='base' and seed<45:
                    np.testing.assert_allclose(p,old['probabilities'][seed-42],atol=1e-4,rtol=1e-4)
                runs.append(p)
        probs[arch,method]=np.stack(runs)
for d in np.unique(reference['dataset']):
    mask=reference['dataset']==d
    y=reference['label'][mask]
    _,g=np.unique(reference['source_group'][mask],return_inverse=True)
    n=g.max()+1
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
    strata=[y==0,y==1,np.ones(len(y),bool)]
    denom=[w@np.bincount(g[ix],minlength=n) for ix in strata]
    def effect(z,balanced=True):
        estimates=[]; draws=[]
        for k in ([0,1] if balanced else [2]):
            ix=strata[k]
            estimates.append(z[:,ix].mean(-1)*100)
            draws.append(100*(w@np.bincount(g[ix],weights=z[:,ix].mean(0),minlength=n))/denom[k])
        val=np.mean(estimates,axis=0)
        lo,hi=np.percentile(np.mean(draws,axis=0),[2.5,97.5])
        return val.mean(),lo,hi,*val
    def fmt(rec):
        return f'{rec[0]:+.2f} [{rec[1]:+.2f}, {rec[2]:+.2f}]'
    values={}
    for (arch,method),p0 in probs.items():
        p=p0[:,:,mask]
        pred=p.argmax(-1)
        ok=pred==y
        for view,idx in {**views,**{c:[j] for j,c in enumerate(cells)}}.items():
            values[arch,method,view]=ok[:,idx].mean(1)
        for key,ix,jx in [('Triple',[0],[7]),('Noisy',[7,8,9],[10,14,15])]:
            a=ok[:,ix]; b=ok[:,jx]
            values[arch,method,key+' harm']=(a&~b).mean(1)
            values[arch,method,key+' recovery']=(~a&b).mean(1)
        for s in range(3):
            clean=balanced_accuracy_score(y,pred[s,0])
            for j,c in enumerate(cells):
                conf=p[s,j].max(-1).astype(float)
                ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok[s,j]-conf)).sum()/len(y)
                neg,pos=[ok[s,j,y==k].mean() for k in [0,1]]
                uar=(neg+pos)/2
                metrics.append(dict(dataset=d,arch=arch,method=method,seed=42+s,condition=c,
                        uar=uar,macro_f1=f1_score(y,pred[s,j],average='macro'),acc2=ok[s,j].mean(),
                        ece=ece,gap=clean-uar,neg_recall=neg,pos_recall=pos))
    for (arch,method,view),z in list(values.items()):
        if arch=='TMC':
            values['Average',method,view]=(z+values['Softmax',method,view])/2
    for arch in ['Average',*archs]:
        lookup={}
        for (a,method,view),z in values.items():
            if a!=arch or method=='base':continue
            for ctrl in ([c for c in methods if c!=method] if method==main else ['base']):
                stats=effect(z-values[a,ctrl,view],not ('harm' in view or 'recovery' in view))
                lookup[method,ctrl,view]=stats
                effects.append(dict(dataset=d,arch=a,method=method,control=ctrl,view=view,
                              delta=stats[0],lo=stats[1],hi=stats[2],**{f'seed_{i}':v for i,v in enumerate(stats[3:],42)}))
        lines+=[f'## {d} · {arch}','','| Method | Clean UAR | Triple UAR | Triple macro-F1 | Acc-2 | ECE | Gap | Noisy ASR UAR | Triple Δ vs base |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for method in methods:
            group=[r for r in metrics if r['dataset']==d and r['method']==method and (arch=='Average' or r['arch']==arch)]
            for view,idx in views.items():
                subset=[r for r in group if cells.index(r['condition']) in idx]
                row=dict(dataset=d,arch=arch,method=method,view=view)
                row.update({k:100*np.mean([r[k] for r in subset]) for k in ['uar','macro_f1','acc2','ece','gap','neg_recall','pos_recall']})
                summary.append(row)
            clean,_,_,triple,_,noisy=summary[-6:]
            nums=[clean['uar'],*[triple[k] for k in ['uar','macro_f1','acc2','ece','gap']],noisy['uar']]
            interval='—' if method=='base' else fmt(lookup[method,'base','Triple'])
            lines.append('| '+method+' | '+' | '.join(f'{v:.2f}' for v in nums)+' | '+interval+' |')
        lines+=['',f'| {main} minus control | Clean Δ | Triple Δ | Noisy ASR Δ | Triple Δ seeds 42–44 |',
                '|---|---:|---:|---:|---:|']
        for ctrl in methods:
            if ctrl==main: continue
            z=lookup[main,ctrl,'Triple']
            lines.append('| '+ctrl+' | '+' | '.join(fmt(lookup[main,ctrl,v]) for v in ['Clean','Triple','Noisy ASR'])+' | '+', '.join(f'{v:+.2f}' for v in z[3:])+' |')
        lines+=['','| Triple recall | Negative | Positive | Δ negative vs base | Δ positive vs base |','|---|---:|---:|---:|---:|']
        for method in methods:
            z=values[arch,method,'Triple']
            diff=z-values[arch,'base','Triple']
            recalls=[]
            bounds=[]
            for k in (0,1):
                m=y==k
                recalls.append(f'{100*z[:,m].mean():.2f}')
                draws=100*(w@np.bincount(g[m],weights=diff[:,m].mean(0),minlength=n))/denom[k]
                bounds.append(fmt([100*diff[:,m].mean(),*np.percentile(draws,[2.5,97.5])]))
            lines.append('| '+method+' | '+' | '.join(recalls+bounds)+' |')
        lines.append('')
for file,rows in [('metrics',metrics),('effects',effects),('summary',summary)]:
    with (R/f'{name}_{file}.csv').open('w') as h:
        writer=csv.DictWriter(h,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
(R/f'{name}.md').write_text('\n'.join(lines)+'\n')
