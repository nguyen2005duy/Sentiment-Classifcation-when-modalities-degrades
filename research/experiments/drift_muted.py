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
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
        P.append(np.stack([b.infer(net,inp,np.arange(384),('masked',None,t)) for a,t in modes]))
p=np.array(P).reshape(2,6,10,384,2)
np.testing.assert_array_equal(p[:,:,1],p[:,:,4])
np.testing.assert_array_equal(p[:,:,1],p[:,:,7])
np.savez_compressed(R/'drift_muted.npz',p=p,sample_id=ids,label=label)

z=dict(np.load(R/'drift_probe.npz'))
z['p']=np.concatenate([z['p'],p[:,:,None]],axis=2)
z['method']=list(z['method'])+['muted']
rows=[]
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
    for key,h in [('audio',1),('joint',3)]:
        B=p[:,:,:,h]
        acc={}
        for b in ([h+3] if j==2 else [h+3,h+6]):
            W=p[:,:,:,b]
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
df.to_csv(R/'drift_muted.csv',index=False)
print(df[(df.method=='muted')&df.metric.isin(['mean_uar','both_correct'])].round(3).to_string(index=False))
