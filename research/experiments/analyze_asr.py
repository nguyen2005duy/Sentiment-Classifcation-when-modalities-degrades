"""Summarize the locked development choice and all controls on official test groups."""
import csv,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,balanced_accuracy_score
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
cache=root/'experiments/features_asr_pairs'
dev=pd.read_csv(R/'asr_development.csv',index_col=0)
pick=json.loads((R/'asr_pick.json').read_text())['pick']
assert pick==dev.loc[dev.eligible,'score'].idxmax()
methods=list(dev.index)
controls={'base':'zero','zero':'base','blend':'zero','swap':'zero','extend':'zero','filtered':'zero',
          'noise':'filtered','random':'isotropic','nearest':'random','isotropic':'zero'}
assert set(controls)==set(methods)
cells=['C','V','A','T','VA','VT','AT','VAT','N95+AT','Dark+AT','VAT+noiseASR','N95','Dark','NoiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']
conditions={'Clean':[0],'Singles':[1,2,3],'Pairs':[4,5,6],'Triple':[7],'Other masks':[8,9],
            'Noisy text alone':[13],'Noisy combined':[10,14,15]}
report=['# Preserving reference text during multimodal training','',
        'The development rule selected **'+pick+'** before test scoring. No model was fitted on MELD or either test split. All entries are percentages or differences in percentage points. Development selection uses mean clean, filtered and noisy UAR averaged over two architectures and seeds 42–44. Only methods within 0.5 points of baseline clean development UAR or better qualify.','',
        '## Paired ASR quality','',
        '| Split | Clips | Filtered WER | Noisy WER | Hypothesis changed |',
        '|---|---:|---:|---:|---:|']
samples=json.loads((cache/'pairs.json').read_text())
ref=np.load(R/'submission_benchmark.npz')
with np.load(cache/'complete.npz') as z:
    np.testing.assert_array_equal([r['sid'] for r in samples],z['sample_id'])
    assert z['features'].shape==(1024,2,2181) and np.isfinite(z['features']).all()
for split in ['fit_ids','validation_ids']:
    rows=[r for r in samples if r['split']==split]
    assert {r['sid'] for r in rows}<=set(ref[split])
    words=sum(r['words'] for r in rows)
    wer=[100*sum(r[f+'_edits'] for r in rows)/words for f in ('filtered','noise')]
    changed=sum(r['filtered']!=r['noise'] for r in rows)
    report.append(f'| {split} | {len(rows)} | {wer[0]:.2f} | {wer[1]:.2f} | {changed} |')
report+=['','Both decodes use the same filtered waveform prefix of up to ten seconds and the same greedy INT8 Whisper base.en decoder. White noise is added at 5 dB SNR for the noisy version. WER uses normalized words against full references. The changed count compares exact decoder strings. The test set uses previously cached ASR features. Only the transcript branch changes under added noise.','',
         '## Development ranking','',
         '| Method | Clean | Filtered | Noisy | Mean | Eligible |','|---|---:|---:|---:|---:|---|']
for name,r in dev.iterrows():
    report.append('| '+name+' | '+' | '.join(f'{100*r[k]:.2f}' for k in ['clean','filtered','noise','score'])+f' | {r.eligible} |')
report+=['','## Held-out comparisons','',
         'Noisy combined averages surgical, N95-style and dark-cloth masks with filtered HuBERT features and transcripts from filtered speech plus noise. Triple uses surgical masking, filtered audio and a transcript decoded without additional noise. Gap subtracts noisy combined UAR from clean UAR. ECE uses ten bins. Each interval is an exploratory 95% paired percentile interval over 4,000 source-group resamples, conditional on the three training seeds. The same test corpora informed earlier research.','']
metrics=[]
contrasts=[]
for d in np.unique(ref['dataset']):
    mask=ref['dataset']==d
    y=ref['label'][mask]
    _,g=np.unique(ref['source_group'][mask],return_inverse=True)
    n=g.max()+1
    weight=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
    den=[weight@np.bincount(g[y==i],minlength=n) for i in [0,1]]
    def contrast(z):
        means=[]; draws=[]
        for label in [0,1]:
            keep=y==label
            means.append(z[:,keep].mean(1))
            draws.append((weight@np.bincount(g[keep],weights=z[:,keep].mean(0),minlength=n))/den[label])
        seeds=50*sum(means)
        return seeds.mean(),*np.percentile(50*sum(draws),[2.5,97.5]),*seeds
    correct={}
    for arch in ['TMC','Softmax']:
        for name in methods:
            with np.load(R/f'asr_{arch}_{name}.npz') as f:
                for k in ['sample_id','fit_ids','label','source_group','dataset','seeds']:
                    np.testing.assert_array_equal(f[k],ref[k])
                assert f['condition'].tolist()==cells and str(f['model'])==arch and str(f['method'])==name
                p=f['probabilities'][:,:,mask]
            assert np.isfinite(p).all() and p.min()>=0
            np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
            ok=p.argmax(-1)==y
            correct[arch,name]=ok.astype(float)
            for i,seed in enumerate(ref['seeds']):
                clean=balanced_accuracy_score(y,p[i,0].argmax(-1))
                for j,c in enumerate(cells):
                    pred=p[i,j].argmax(-1)
                    q=p[i,j].max(-1).astype(float)
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],q),weights=ok[i,j]-q)).sum()/len(y)
                    uar=balanced_accuracy_score(y,pred)
                    metrics.append(dict(dataset=d,arch=arch,method=name,seed=seed,condition=c,uar=uar,
                                   macro_f1=f1_score(y,pred,average='macro'),acc2=ok[i,j].mean(),ece=ece,gap=clean-uar))
    for name in methods:
        correct['Average',name]=(correct['TMC',name]+correct['Softmax',name])/2
    by={}
    for arch in ['Average','TMC','Softmax']:
        for name in methods:
            for control in dict.fromkeys(['base',controls[name],'zero']):
                for view,idx in list(conditions.items())+[('Noise contrast',[10,14,15])]+[(c,[j]) for j,c in enumerate(cells)]:
                    z=correct[arch,name]-correct[arch,control]
                    v=z[:,idx].mean(1)
                    if view=='Noise contrast': v-=z[:,[7,8,9]].mean(1)
                    avg,lo,hi,*seeds=contrast(v)
                    by[arch,name,control,view]=f'{avg:+.2f} [{lo:+.2f}, {hi:+.2f}]'
                    contrasts.append(dict(dataset=d,arch=arch,method=name,control=control,view=view,
                                  delta=avg,lo=lo,hi=hi,**{f'seed_{s}':v for s,v in zip(ref['seeds'],seeds)}))
        report+=['',f'### {d} · {arch}','','| Training | Clean UAR | Triple UAR | Noisy combined UAR | Macro-F1 | Acc-2 | ECE | Gap | Δ noisy vs base (95% CI) |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name in methods:
            subset=[r for r in metrics if r['dataset']==d and (r['arch']==arch or arch=='Average') and r['method']==name]
            def mean(view,key):
                return 100*np.mean([r[key] for r in subset if cells.index(r['condition']) in conditions[view]])
            vals=[mean('Clean','uar'),mean('Triple','uar')]+[mean('Noisy combined',k) for k in ['uar','macro_f1','acc2','ece','gap']]
            report.append('| '+name+' | '+' | '.join(f'{v:.2f}' for v in vals)+' | '+by[arch,name,'base','Noisy combined']+' |')
        report+=['',f"Selected {pick} vs {controls[pick]} on noisy combined UAR {by[arch,pick,controls[pick],'Noisy combined']}. Clean change vs base {by[arch,pick,'base','Clean']}."] 
for stem,records in [('asr_metrics',metrics),('asr_contrasts',contrasts)]:
    pd.DataFrame(records).to_csv(R/f'{stem}.csv',index=False)
(R/'asr_training.md').write_text('\n'.join(report)+'\n')
