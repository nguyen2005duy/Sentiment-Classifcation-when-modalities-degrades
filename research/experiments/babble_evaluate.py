from babble_features import *
import pandas as pd
from sklearn.metrics import roc_auc_score
data=np.load(cache/'projected.npz')
np.testing.assert_array_equal(data['ids'],ids)
np.testing.assert_array_equal(data['mi'],mi)
with np.load(root/'experiments/directional_inputs.npz') as f:
    vis=np.concatenate([f['v_s1'][z['ix'][:256]],mz['vision'][mi,1]])
def views(k):
    j=int(k=='text')
    return {**{str(h):np.concatenate([z[k][:256,h],mz[k][mi,j+min(h,1)]]) for h in range(3)},'B':data[k]}
inp=b.Inputs(views('text'),views('audio'),{'masked':vis},torch.device('cpu'))
conditions=['original','speech_audio','speech_text','speech_joint','white1_audio','white1_text','white1_joint','white2_audio','white2_text','white2_joint']
modes=[('0','0')]+[p for k in ['B','1','2'] for p in [(k,'0'),('0',k),(k,k)]]
methods=['base','a','tav','anchor','high']
archs=['TMC','Softmax']
label=np.r_[z['label'][:256],mz['label'][mi]]
src=np.r_[z['source'][:256],mz['source'][mi]]
morig=np.load(R/'mosi_transfer.npz')
np.testing.assert_array_equal(morig['sample_id'][mi],ids[256:])
P=[]
for i,arch in enumerate(archs):
    for j,s in enumerate(range(42,48)):
        parts=[]
        for method in methods:
            folder={'base':'mosi_models','a':'channel_runs','tav':'channel_runs','anchor':'anchor_runs','high':'drop_runs'}[method]
            key=method
            if method=='tav' and s<45:folder='noise_runs';key='plain'
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/folder/f'{arch}_{s}_{key}.pt',weights_only=True,map_location='cpu'))
            q=np.stack([b.infer(net,inp,np.arange(384),('masked',a,t)) for a,t in modes])
            if method=='base':
                with np.load(R/'shared_runs'/f'{arch}_{s}_base.npz') as f:
                    for h in [0,4,5,6,7,8,9]:
                        aa,tt=modes[h]
                        np.testing.assert_allclose(q[h,:256],f['p'][1,int(aa),int(tt)],atol=1e-5)
                for h,idx in zip([0,4,5,6],[2,3,4,5]):
                    np.testing.assert_allclose(q[h,256:],morig['probabilities'][i,j,0,idx][mi],atol=1e-5)
            parts.append(q)
        P.append(parts)
        print('verified',arch,s)
p=np.array(P).reshape(2,6,len(methods),len(conditions),384,2)
np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
assert np.isfinite(p).all() and p.min()>=0
np.savez_compressed(R/'babble.npz',p=p,sample_id=ids,label=label,source=src,arch=archs,seed=np.arange(42,48),condition=conditions,method=methods)
records=[];effects=[]
audit=pd.read_csv(R/'babble_audit.csv')
lines=['# Competing speech and white noise on the same clips','',
       'All comparisons keep the synthetic surgical mask fixed. Each clip receives a 5 dB mixture of four distinct training video sources. This simulates competing speech. Source IDs cannot guarantee distinct speakers. The reference uses unperturbed speech decoded by Whisper. Extra transcript loss is UAR under acoustic corruption alone minus UAR under transcript corruption alone. Positive values mean that corrupting the transcript hurt more. White noise averages two draws for MOSEI and MELD and one for MOSI.','',
       'Intervals independently resample training seeds and whole source videos or dialogues 8,000 times. Both architectures are retained. All three corpora are exploratory. [Protocol](../experiments/babble_protocol.md).','']
for index,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(index*128,index*128+128);y=label[ix]
    groups,g=np.unique(src[ix],return_inverse=True);n=len(groups)
    q=p[:,:,:,:,ix]
    for i,j,k,h in np.ndindex(q.shape[:4]):
        if index==2 and h>=7:continue
        zz=q[i,j,k,h]
        scores=b.scores(y,zz)
        records.append(dict(dataset=d,arch=archs[i],seed=42+j,method=methods[k],condition=conditions[h],
            **{c:100*scores[c] for c in ['uar','macro_f1','acc2','ece']},auc=100*roc_auc_score(y,zz[:,1])))
    hit=(q.argmax(-1)==y).astype(float)
    rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    valid=(den[0]>0)&(den[1]>0)
    def white(h):return hit[:,:,0,h] if index==2 else (hit[:,:,0,h]+hit[:,:,0,h+3])/2
    x=hit[:,:,0]
    diffs={'speech audio loss':x[:,:,0]-x[:,:,1],'speech transcript loss':x[:,:,0]-x[:,:,2],
           'speech joint loss':x[:,:,0]-x[:,:,3],'white joint loss':x[:,:,0]-white(6),
           'extra transcript loss under speech':x[:,:,1]-x[:,:,2],
           'extra transcript loss under white noise':white(4)-white(5),
           'change in extra loss':x[:,:,1]-x[:,:,2]-white(4)+white(5)}
    diffs.update({m+' minus base under speech':hit[:,:,k,3]-x[:,:,3] for k,m in enumerate(methods) if k})
    lines+=[f'## {d}','',f'128 examples from {n} sources. Competing speech WER was {100*audit.errors.iloc[ix].sum()/audit.words.iloc[ix].sum():.1f}%.','',
            '| Comparison | UAR points | 95% interval | Negative recall Δ | Positive recall Δ |','|---|---:|---:|---:|---:|']
    for k,delta in diffs.items():
        a=100*delta.mean(0)
        pts=[];draws=[]
        for c in [0,1]:
            sel=y==c
            h=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in a])
            draws.append(((w[valid]@h.T)*u[valid]).sum(1)/den[c][valid])
            pts.append(a[:,sel].mean(1))
        lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
        avg=np.mean(pts)
        effects.append(dict(dataset=d,contrast=k,delta=avg,low=lo,high=hi,negative=pts[0].mean(),positive=pts[1].mean(),
                            positive_seeds=int((np.mean(pts,0)>0).sum()),sources=n,draws=valid.sum()))
        lines.append(f'| {k} | {avg:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {pts[0].mean():+.2f} | {pts[1].mean():+.2f} |')
    lines.append('')
df=pd.DataFrame(records)
df['gap']=df.groupby(['dataset','arch','seed','method']).uar.transform('first')-df.uar
df.to_csv(R/'babble_metrics.csv',index=False)
pd.DataFrame(effects).to_csv(R/'babble_effects.csv',index=False)
lines+=['The method labels a and tav mean acoustic-only and all-channel filtering. Anchor is the rank-one correction. High directs dropout to the higher-disagreement transcript. All four interventions were trained exclusively on MOSEI. The same official clips are used for both noise types.','',
        '[Per-run metrics](babble_metrics.csv) · [Contrasts](babble_effects.csv) · [Waveform checks](babble_audit.csv)']
(R/'babble.md').write_text('\n'.join(lines)+'\n')
