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
methods=['base','contrast','white','speech','span','random']
archs=['TMC','Softmax']
label=np.r_[z['label'][:256],mz['label'][mi]]
src=np.r_[z['source'][:256],mz['source'][mi]]
morig=np.load(R/'mosi_transfer.npz')
np.testing.assert_array_equal(morig['sample_id'][mi],ids[256:])
P=[]
for arch in archs:
    for seed in range(42,48):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'silent_runs'/f'{arch}_{seed}_silent.pt',map_location='cpu',weights_only=True))
        P.append(np.stack([b.infer(net,inp,np.arange(384),('masked',None,t)) for a,t in modes]))
p=np.array(P).reshape(2,6,10,384,2)
np.testing.assert_array_equal(p[:,:,1],p[:,:,4])
np.testing.assert_array_equal(p[:,:,1],p[:,:,7])
np.savez_compressed(R/'silent_probe.npz',p=p,sample_id=ids,label=label)

z=dict(np.load(R/'drift_probe.npz'))
z['p']=np.concatenate([z['p'][:,:,:2],np.load(R/'drift_muted.npz')['p'][:,:,None],p[:,:,None]],axis=2)
z['method']=['base','contrast','muted','silent']
rows=[];extra=[]
for j,ds in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128)
    p=z['p'][:,:,:,:,ix]
    y=z['label'][ix]
    groups,g=np.unique(z['source'][ix],return_inverse=True)
    n=len(groups);rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    assert all((k>0).all() for k in den)
    for ia,is_,im,ic in np.ndindex(p.shape[:4]):
        if j==2 and ic>=7:continue
        sc=b.scores(z['label'][ix],p[ia,is_,im,ic])
        extra.append(dict(dataset=ds,arch=archs[ia],seed=is_+42,method=z['method'][im],condition=conditions[ic],
                          **{key:100*sc[key] for key in ['uar','macro_f1','acc2','ece']}))
    for key,h in [('audio',1),('joint',3)]:
        B=p[:,:,:,h]
        acc={}
        for draw_idx in ([h+3] if j==2 else [h+3,h+6]):
            W=p[:,:,:,draw_idx]
            bp,wp=B.argmax(-1),W.argmax(-1)
            for k,a in [('mean_uar',((bp==y).astype(float)+(wp==y).astype(float))/2),('switch',bp!=wp),('to_positive',bp>wp),('to_negative',bp<wp),
                        ('absolute_probability',abs(B[...,1].astype(float)-W[...,1])),
                        ('both_correct',(bp==y)&(wp==y)),('either_correct',(bp==y)|(wp==y))]:
                acc.setdefault(k,[]).append(a)
        vals={k:100*np.mean(v,axis=(0,1)) for k,v in acc.items()}
        np.testing.assert_allclose(vals['switch'],vals['to_positive']+vals['to_negative'],atol=1e-7)
        np.testing.assert_allclose(vals['switch'],vals['either_correct']-vals['both_correct'],atol=1e-7)
        for metric,a in vals.items():
            for i,m in enumerate(z['method']):
                diff=a[:,i]-a[:,0]
                pts=[];draws=[]
                for c in [0,1]:
                    sel=y==c
                    pts.append(a[:,i,sel].mean())
                    hsum=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in diff])
                    draws.append(((w@hsum.T)*u).sum(1)/den[c])
                lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
                rows.append(dict(dataset=ds,channel=key,method=m,metric=metric,score=np.mean(pts),
                                 delta=np.mean([diff[:,y==c].mean() for c in [0,1]]),low=lo,high=hi,neg=pts[0],pos=pts[1]))
df=pd.DataFrame(rows)
df.to_csv(R/'silent_probe.csv',index=False)
print(df[(df.method=='silent')&df.metric.isin(['mean_uar','both_correct'])].round(3).to_string(index=False))
extra=pd.DataFrame(extra)
extra['gap']=extra.groupby(['dataset','arch','seed','method']).uar.transform('first')-extra.uar
extra.to_csv(R/'silent_probe_metrics.csv',index=False)
guard=[]
full=b.Inputs({'reference':mz['text'][:,0].copy()},{'clean':mz['audio'][:,0].copy()},{'clean':mz['vision'][:,0].copy()},torch.device('cpu'))
for arch in archs:
    for seed in range(42,48):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'silent_runs'/f'{arch}_{seed}_silent.pt',map_location='cpu',weights_only=True))
        sc=b.scores(mz['label'],b.infer(net,full,np.arange(656),('clean',None,'reference')))
        guard.append(dict(dataset='CMU-MOSI',method='silent',seed=seed,arch=arch,**{key:100*sc[key] for key in ['uar','macro_f1','acc2','ece']}))
pd.DataFrame(guard).to_csv(R/'silent_mosi_clean.csv',index=False)
base=pd.read_csv(R/'drift_muted_clean.csv')
silent=pd.read_csv(R/'silent_metrics.csv')
corrected=pd.read_csv(R/'drift_metrics.csv')
cm=pd.read_csv(R/'drift_mosi_clean.csv')
cm['dataset']='CMU-MOSI'
clean=pd.concat([base,pd.DataFrame(guard),silent[(silent.method=='silent')&(silent.condition=='C')],
                 corrected[(corrected.method=='contrast')&(corrected.condition=='C')],cm[cm.method=='contrast']])
lines=['# Does the direct acoustic input help?','',
       'The paired baseline uses all inputs. Contrast removes the direction between interference types. Muted uses the paired network with acoustic input set to zero at test time. Silent uses the same architecture trained and tested with zero acoustic input. Whisper still receives speech. Clean UAR uses all available test clips per dataset. Joint UAR averages performance across competing speech and white noise for 128 paired clips per corpus. Both correct is balanced recall for clips classified correctly under both noise types. Switching measures how often the predicted sentiment changes between noise types, weighting the two true classes equally. Intervals resample source groups and training seeds, retaining both architectures. All comparisons are exploratory.','']
for ds in ['CMU-MOSEI','MELD','CMU-MOSI']:
    scores=clean[clean.dataset==ds].groupby('method').uar.mean()
    lines+=[f'## {ds}','','| Input | Clean UAR | Joint UAR | Joint Δ [95% interval] | Both correct | Switching |','|---|---:|---:|---:|---:|---:|']
    for k in z['method']:
        sel=(df.dataset==ds)&(df.method==k)&(df.channel=='joint')
        sub=df[sel].set_index('metric')
        a=sub.loc['mean_uar']
        values=extra[(extra.dataset==ds)&(extra.method==k)].groupby('condition').uar.mean()
        white=np.mean([v for c,v in values.items() if c.startswith('white') and c.endswith('joint')])
        np.testing.assert_allclose(a.score,(values['speech_joint']+white)/2,atol=1e-6)
        lines.append(f"| {k} | {scores[k]:.2f} | {a.score:.2f} | {a.delta:+.2f} [{a.low:+.2f}, {a.high:+.2f}] | {sub.loc['both_correct'].score:.2f} | {sub.loc['switch'].score:.2f} |")
    lines+=['']
(R/'silent_comparison.md').write_text('\n'.join(lines)+'\n')
