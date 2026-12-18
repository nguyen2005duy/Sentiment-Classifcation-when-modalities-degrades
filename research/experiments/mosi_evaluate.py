"""Run previously frozen models and source-paired transfer comparisons."""
from mosi_features import *
import run_submission_benchmark as b
import pandas as pd
from sklearn.metrics import roc_auc_score
R=b.STEM.parent
z=np.load(cache/'projected.npz')
np.testing.assert_array_equal(z['ids'],ids)
labels=z['label'];source=z['source']
inp=b.Inputs(*[{str(j):z[k][:,j].copy() for j in range(z[k].shape[1])} for k in ['text','audio','vision']],torch.device('cpu'))
conditions={'clean':'000','asr':'001','mask':'101','audio':'111','text':'102','joint':'112','unmasked_noise':'012'}
methods=['base','t','a','v','ta','tv','av','tav','diagonal','rotated','mean','capped','unit','zero','permuted']
archs=['TMC','Softmax']
def model_path(arch,seed,m):
    if m=='base' or (m=='mean' and seed>=45):folder='mosi_models'
    elif m=='mean' or (m=='tav' and seed<45):
        folder='noise_runs'
        if m=='tav':m='plain'
    elif m in methods[-4:]:folder='rank_runs'
    else:folder='channel_runs'
    return R/folder/f'{arch}_{seed}_{m}.pt'
preds=[];records=[]
for arch in archs:
    for s in range(42,48):
        models=[]
        for m in methods:
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(model_path(arch,s,m),map_location='cpu',weights_only=True))
            q=[]
            for name,c in conditions.items():
                p=b.infer(net,inp,np.arange(len(ids)),tuple(c))
                scores=b.scores(labels,p)
                if name=='clean':base=scores['uar']
                q.append(p)
                records.append(dict(arch=arch,seed=s,method=m,condition=name,**{k:100*scores[k] for k in ['uar','macro_f1','acc2','ece']},
                                 gap=100*(base-scores['uar']),auc=100*roc_auc_score(labels,p[:,1]),positive_rate=100*p.argmax(1).mean()))
            models.append(q)
        preds.append(models)
        print('scored',arch,s)
probs=np.array(preds).reshape(2,6,len(methods),len(conditions),len(ids),2)
np.testing.assert_allclose(probs.sum(-1),1,atol=1e-6)
assert np.isfinite(probs).all() and probs.min()>=0
np.savez_compressed(R/'mosi_transfer.npz',probabilities=probs,arch=archs,seed=np.arange(42,48),method=methods,
                    condition=list(conditions),sample_id=ids,source=source,label=labels)
metrics=pd.DataFrame(records);metrics.to_csv(R/'mosi_metrics.csv',index=False)
groups,g=np.unique(source,return_inverse=True)
n=len(groups)
w=np.random.default_rng(1207).multinomial(n,np.ones(n)/n,4000).astype(float)
den=[w@np.bincount(g[labels==c],minlength=n) for c in [0,1]]
valid=(den[0]>0)&(den[1]>0)
correct=(probs.argmax(-1)==labels)
effects=[]
audit=pd.read_csv(R/'mosi_audit.csv')
lines=['# Zero-shot transfer to CMU-MOSI','',f'All {len(ids)} non-neutral test clips from {n} videos. Training and all fitted transformations used MOSEI alone. {int((z["frames"]==0).sum())} clips with no detected face use zero visual features. {int((z["samples"]==160000).sum())} clips reached the speech duration cap. Corpus WER changed from {100*audit.errors_original.sum()/audit.words.sum():.1f}% to {100*audit.errors_noisy.sum()/audit.words.sum():.1f}%.','',
       'Clean uses reference text, original audio and visible faces. Joint uses a surgical overlay with the same noisy speech at 5 dB SNR entering HuBERT and Whisper. Gaps are clean minus joint UAR. Results are percentages and differences are in points. Intervals resample whole videos and hold fitted models fixed. A previous pipeline evaluated these test clips. [Study design](../experiments/mosi_protocol.md).','']
for arch,sl in [('mean',slice(None)),('TMC',slice(1)),('Softmax',slice(1,2))]:
    lines+=[f'## {arch}','','| Method | Clean UAR | Joint UAR | Macro-F1 | Acc-2 | ECE | Gap | Joint Δ vs base [95% interval] |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for i,m in enumerate(methods):
        sub=metrics[metrics.method==m]
        if arch!='mean':sub=sub[sub.arch==arch]
        for j,c in enumerate(conditions):
            delta=100*(correct[sl,:,i,j].astype(float)-correct[sl,:,0,j]).mean((0,1))
            point=np.mean([delta[labels==h].mean() for h in [0,1]])
            draws=np.mean([(w[valid]@np.bincount(g[labels==h],weights=delta[labels==h],minlength=n))/den[h][valid] for h in [0,1]],0)
            lo,hi=np.percentile(draws,[2.5,97.5])
            effects.append(dict(arch=arch,method=m,condition=c,delta=point,low=lo,high=hi,draws=valid.sum()))
            if c=='joint':interval=f'{point:+.2f} [{lo:+.2f}, {hi:+.2f}]'
        values=[sub[sub.condition=='clean'].uar.mean(),*[sub[sub.condition=='joint'][k].mean() for k in ['uar','macro_f1','acc2','ece','gap']]]
        lines.append('| '+m+' | '+' | '.join(f'{v:.2f}' for v in values)+' | '+interval+' |')
    lines.append('')
pd.DataFrame(effects).to_csv(R/'mosi_effects.csv',index=False)
(R/'mosi_transfer.md').write_text('\n'.join(lines))
print('Saved',len(records),'score rows')
