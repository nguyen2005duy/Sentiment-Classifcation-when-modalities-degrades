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
for i,arch in enumerate(archs):
    for j,s in enumerate(range(42,48)):
        parts=[]
        for method in methods:
            folder='mosi_models' if method=='base' else 'drift_runs'
            key=method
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
np.savez_compressed(R/'drift_probe.npz',p=p,sample_id=ids,label=label,source=src,arch=archs,seed=np.arange(42,48),condition=conditions,method=methods)
from subprocess import run
run([sys.executable,'-u',str(Path(__file__).with_name('drift_archive.py'))],check=True)
effects=[];metrics=[]
lines=['# Can equal-SNR noise contrasts reduce prediction drift?','',
'The [protocol](../experiments/drift_protocol.md) defines five fixed projections. Contrast removes the average direction between competing speech and white noise. White and speech remove the corresponding mean displacement from unperturbed speech. Span removes both. Random removes one unrelated direction. All use only fit clips. Inference absorbs each projection into the first acoustic layer.','',
'Drift is the difference in the proportion of positive decisions under competing speech versus white noise with the transcript and masked video fixed, giving each true class equal weight. Positive drift means competing speech produces more positive decisions. The first interval is for the change in drift compared with paired training. Joint UAR averages the two noise types equally, with noise applied to both speech paths. All figures are percentages or percentage points. Intervals resample six seeds and source groups 8,000 times.','']
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128)
    y=label[ix]
    groups,g=np.unique(src[ix],return_inverse=True)
    n=len(groups);rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    valid=(den[0]>0)&(den[1]>0)
    def compare(metric,delta,method,control):
        draws=[];pts=[]
        for c in [0,1]:
            sel=y==c
            h=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in delta])
            draws.append(100*((w[valid]@h.T)*u[valid]).sum(1)/den[c][valid])
            pts.append(100*delta[:,sel].mean(1))
        lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
        val=np.mean(pts)
        effects.append(dict(dataset=d,metric=metric,method=method,control=control,delta=val,low=lo,high=hi,
                            negative=np.mean(pts[0]),positive=np.mean(pts[1]),positive_seeds=int((np.mean(pts,0)>0).sum())))
        return f'{val:+.2f} [{lo:+.2f}, {hi:+.2f}]'
    def balanced(a):
        return 100*np.mean([a[:,y==c].mean() for c in [0,1]])
    block=p[:,:,:,:,ix]
    for ia,s,k,h in np.ndindex(block.shape[:4]):
        if j==2 and h>=7:continue
        zz=block[ia,s,k,h]
        sc=b.scores(y,zz)
        metrics.append(dict(dataset=d,arch=archs[ia],seed=42+s,method=methods[k],condition=conditions[h],
            **{c:100*sc[c] for c in ['uar','macro_f1','acc2','ece']},auc=100*roc_auc_score(y,zz[:,1])))
    pred=block.argmax(-1)
    hits=(pred==y).mean(0)
    dec=pred.mean(0)
    conf=block[...,1].astype(float).mean(0)
    def white(t,h):return t[:,:,h] if j==2 else (t[:,:,h]+t[:,:,h+3])/2
    vals={'drift':dec[:,:,1]-white(dec,4),'probability drift':conf[:,:,1]-white(conf,4),
          'white':white(hits,6),'speech':hits[:,:,3],'joint':(white(hits,6)+hits[:,:,3])/2,'original':hits[:,:,0]}
    lines+=[f'## {d}','','| Method | Drift | Drift Δ | Joint UAR | Joint Δ | White Δ | Speech Δ |','|---|---:|---:|---:|---:|---:|---:|']
    for k,m in enumerate(methods):
        diffs={metric:compare(metric,a[:,k]-a[:,0],m,'base') for metric,a in vals.items()}
        if k>1:
            for metric,a in vals.items():compare(metric,a[:,1]-a[:,k],'contrast',m)
        lines.append(f"| {m} | {balanced(vals['drift'][:,k]):+.2f} | {diffs['drift']} | {balanced(vals['joint'][:,k]):.2f} | {diffs['joint']} | {diffs['white']} | {diffs['speech']} |")
    lines+=['']
    # Full MOSI clean guardrail, including all 656 cases.
np.savez_compressed(R/'drift_ids.npz',ids=ids)
df=pd.DataFrame(metrics)
df['gap']=df.groupby(['dataset','arch','method','seed']).uar.transform('first')-df.uar
df.to_csv(R/'drift_probe_metrics.csv',index=False)
pd.DataFrame(effects).to_csv(R/'drift_probe_effects.csv',index=False)
(R/'drift_probe.md').write_text('\n'.join(lines)+'\n')
full=b.Inputs({'reference':mz['text'][:,0].copy()},{'clean':mz['audio'][:,0].copy()},{'clean':mz['vision'][:,0].copy()},torch.device('cpu'))
guard=[]
for i,arch in enumerate(archs):
    for j,s in enumerate(range(42,48)):
        for k,m in enumerate(methods):
            folder='mosi_models' if m=='base' else 'drift_runs'
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/folder/f'{arch}_{s}_{m}.pt',weights_only=True,map_location='cpu'))
            zz=b.infer(net,full,np.arange(656),('clean','clean','reference'))
            if k==0:np.testing.assert_allclose(zz,morig['probabilities'][i,j,0,0],atol=1e-5)
            sc=b.scores(mz['label'],zz)
            guard.append(dict(method=m,arch=arch,seed=s,**{c:100*sc[c] for c in ['uar','macro_f1','acc2','ece']}))
pd.DataFrame(guard).to_csv(R/'drift_mosi_clean.csv',index=False)
