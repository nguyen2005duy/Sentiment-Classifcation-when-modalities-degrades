"""Post-hoc polarity audit. Run after paired_shift.py from project root."""
from pathlib import Path
import csv
import numpy as np
from sklearn.metrics import f1_score

root = Path(__file__).resolve().parents[1]/'results'
b = np.load(root/'submission_benchmark.npz')
r = np.load(root/'equal_area_faces.npz')
models = ['Softmax','TMC','EF-TMC']
styles = ['s1','s3','dark']
assert list(b['model'][:3]) == models and list(b['condition'][4:8]) == [
    'Filtered audio + Whisper'+s for s in ['', ' + S1',' + S3',' + dark cloth']]
assert list(r['views']) == ['clean','mouth_blue','eyes_blue','mouth_dark','eyes_dark']
s = np.load(root/'paired_shift.npz')
assert np.array_equal(s['sample_id'],b['sample_id']) and np.array_equal(s['seeds'],b['seeds'])
lines = ['# Does facial occlusion change predicted polarity?', '',
'Exploratory analysis on previously inspected test sets. The main contrasts hold filtered HuBERT audio and Whisper text fixed. A separate S1 control holds original audio and reference text fixed. Changes are percentage points relative to clean video unless specified. Each row averages paired changes across seeds 42–44. Summary rows give equal weight to each model and style before resampling. Intervals are unadjusted 95% percentiles of 4,000 source-group bootstrap draws, conditional on fitted models. Counts across overlapping comparisons are descriptive.','',
'The shared correction adds the mean clean minus surgical visual embedding from 1,182 MOSEI training calibration clips to any masked embedding. The specific variant uses calibration pairs for the matching style, so S3 and dark are no longer unseen for that variant. No labels or test statistics determine the offset. Both assume a known masked input.','']
records=[]
def bootstrap(g,y):
    _,idx=np.unique(g,return_inverse=True)
    n=idx.max()+1
    weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
    def effect(z,cls=None):
        mask=np.ones(len(y),bool) if cls is None else y==cls
        val=np.bincount(idx,weights=z*mask,minlength=n)
        cnt=np.bincount(idx,weights=mask,minlength=n)
        return z[mask].mean(),(weights@val)/(weights@cnt)
    return effect

def ci(pair):
    x,z=pair
    a,c=np.percentile(100*z,[2.5,97.5])
    return f'{100*x:+.2f} [{a:+.2f}, {c:+.2f}]'

def stats(y,p):
    pred=(p>.5).astype(int)
    pos=pred[y==1].mean()
    neg=1-pred[y==0].mean()
    conf=np.maximum(p,1-p)
    bins=np.searchsorted(np.linspace(0,1,11)[1:],conf,side="left")
    ece=np.abs(np.bincount(bins,weights=(pred==y)-conf)).sum()/len(y)
    return dict(p_positive=p.mean(),positive_recall=pos,negative_recall=neg,uar=(pos+neg)/2,
                acc2=(pred==y).mean(),macro_f1=f1_score(y,pred,average='macro'),ece=ece)

def summary(p,base,effect):
    delta=(p-base).mean(0)
    correct=((p>.5).astype(float)-(base>.5)).mean(0)
    pos=effect(correct,1)
    neg=effect(-correct,0)
    uar=tuple((a+c)/2 for a,c in zip(pos,neg))
    return ' | '.join(map(ci,[effect(delta),pos,neg,uar]))

for d in np.unique(b['dataset']):
    keep=b['dataset']==d
    y=b['label'][keep]
    eff=bootstrap(b['source_group'][keep],y)
    lines+=['## '+d+' ('+str(len(y))+' clips)','',
            '| View | Δ P(positive) | Δ positive recall | Δ negative recall | Δ UAR |',
            '|---|---:|---:|---:|---:|']
    data={}
    for m,name in enumerate(models):
        for j,k in enumerate(styles):
            for variant in ['clean','masked','shared','specific']:
                if variant in ('clean','masked'):
                    p=b['probabilities'][:,m,4 if variant=='clean' else 5+j,:,1]
                else:
                    p=s[name+'_'+k+'_'+variant][:,:,1]
                assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
                p=p[:,keep].astype(float)
                data.setdefault(variant,[]).append(p)
                for seed,row in zip(b['seeds'],p):
                    records.append(dict(dataset=d,model=name,style=k,variant=variant,seed=seed,**stats(y,row)))
    clean,raw,shared,specific=[np.vstack(data[k]) for k in ['clean','masked','shared','specific']]
    for title,p,q in [('All masks',raw,clean),('Shared vs masked',shared,raw),('Specific vs masked',specific,raw)]:
        lines.append(f'| {title} | '+summary(p,q,eff)+' |')
    for i,k in enumerate(styles):
        masked_k=np.vstack(data['masked'][i::3])
        clean_k=np.vstack(data['clean'][i::3])
        lines.append('| '+k+' | '+summary(masked_k,clean_k,eff)+' |')
    assert list(b['condition'][:2])==['Reference clean','Vision only degraded']
    ref=b['probabilities'][:,:3,:2,:,1][...,keep].reshape(9,2,-1).astype(float)
    lines.append('| s1 with original audio and reference text | '+summary(ref[:,1],ref[:,0],eff)+' |')
    lines+=['',f'Mean positive probability fell in {((raw-clean).mean(1)<0).sum()}/27 model × seed × mask cells. '
            f'Positive recall fell in {((raw[:,y==1]>.5).mean(1)<(clean[:,y==1]>.5).mean(1)).sum()}/27.','',
            'Within positive clips the probability change was '+ci(eff((raw-clean).mean(0),1))+
            ' and within negative clips it was '+ci(eff((raw-clean).mean(0),0))+'.','',
            '| Model and view | Acc-2 | UAR | Macro-F1 | ECE |','|---|---:|---:|---:|---:|']
    for name in models:
        for v in data:
            rows=[a for a in records if a['dataset']==d and a['variant']==v and a['model']==name]
            lines.append('| '+name+' '+v+' | '+' | '.join(f"{np.mean([a[key] for a in rows]):.4f}" for key in ['acc2','uar','macro_f1','ece'])+' |')
    idx=r['dataset']==d
    z=r['probabilities'][...,1][:,:,idx]
    region=bootstrap(r['source_group'][idx],r['label'][idx])
    mouth=z[:,[1,3]].mean(1)
    eyes=z[:,[2,4]].mean(1)
    lines+=['','Equal-area TMC control on 160 clips, averaging two appearances and up to three frames. '
            'Mouth minus eyes Δ P(positive) was '+ci(region((mouth-eyes).mean(0)))+
            '. Mouth minus re-encoded clean was '+ci(region((mouth-z[:,0]).mean(0)))+
            ' and eyes minus re-encoded clean was '+ci(region((eyes-z[:,0]).mean(0)))+'.','']
lines+=['The probability changes describe classifier outputs. They cannot establish underlying human sentiment or separate lost expression cues from overlay artifacts. All three models share a visual encoder. The equal-area control reuses a subset of the benchmark.','',
        '[Per-seed metrics](polarity_metrics.csv) · [Offset experiment](../experiments/paired_shift.py) · [Audit script](../experiments/polarity_audit.py)']
(root/'polarity_audit.md').write_text('\n'.join(lines)+'\n')
with (root/'polarity_metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
