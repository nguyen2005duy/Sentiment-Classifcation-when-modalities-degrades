"""Evaluate equal-budget dropout on shared noise in all three test corpora."""
from drop_train import R,b,root,np,torch,methods,dest
from sklearn.metrics import roc_auc_score
import pandas as pd
torch.set_num_threads(1)
z=np.load(root/'experiments/shared_speech/projected.npz')
m=np.load(root/'experiments/mosi_speech/projected.npz')
a=np.load(root/'experiments/directional_inputs.npz')
ref=np.load(R/'mosi_transfer.npz')
np.testing.assert_array_equal(m['ids'],ref['sample_id'])
np.testing.assert_array_equal(z['ids'],a['ids'][z['ix']])
def inp(t,x,v):
    return b.Inputs(*[{str(i):k[:,i].copy() for i in range(k.shape[1])} for k in (t,x,v)],torch.device('cpu'))
old=inp(z['text'][:256],z['audio'][:256],np.stack([a['v_'+k][z['ix'][:256]] for k in ['clean','s1']],1))
new=inp(*[m[k] for k in ['text','audio','vision']])
records=[];effects=[];exposure=[];probs=[]
archs=['TMC','Softmax']
arms=['base']+methods
for i,arch in enumerate(archs):
    for j,s in enumerate(range(42,48)):
        out=[]
        with np.load(R/'shared_runs'/f'{arch}_{s}_base.npz') as f:
            np.testing.assert_array_equal(f['ids'],z['ids'][:256])
            old_base=f['p']
        for arm in arms:
            path=R/('mosi_models' if arm=='base' else 'drop_runs')/f'{arch}_{s}_{arm}.pt'
            if arm!='base':
                with np.load(path.with_suffix('.npz')) as f:
                    n,ndrop,nchanged,ordinary,assigned=f['stats']
                    assert n==6478*12
                    exposure.append(dict(arch=arch,seed=s,method=arm,n=n,dropped=ndrop,changed=nchanged,
                                         ordinary_distance=ordinary/ndrop,assigned_distance=assigned/ndrop))
            model=b.MODELS[arch](256,192,128,1,1,1,h=64)
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            joint=b.infer(model,new,np.arange(656),('1','1','2'))
            pp=[]
            for draw in [1,2]:
                q=b.infer(model,old,np.arange(256),('1',str(draw),str(draw)))
                if arm=='base':
                    np.testing.assert_allclose(q,old_base[1,draw,draw],atol=1e-5)
                    np.testing.assert_allclose(joint,ref['probabilities'][i,j,0,5],atol=1e-5)
                pp.append(np.concatenate([q,joint]))
            out.append(pp)
        probs.append(out)
        print('verified',arch,s)
exposure=pd.DataFrame(exposure)
assert (exposure.groupby('seed').dropped.nunique()==1).all()
exposure.to_csv(R/'drop_exposure.csv',index=False)
probs=np.array(probs).reshape(2,6,5,2,912,2)
np.testing.assert_allclose(probs.sum(-1),1,atol=1e-6)
assert probs.min()>=0
ids=np.r_[z['ids'][:256],m['ids']]
labels=np.r_[z['label'][:256],m['label']]
sources=np.r_[z['source'][:256],m['source']]
np.savez_compressed(R/'drop_probe.npz',sample_id=ids,label=labels,source=sources,probabilities=probs,method=arms,arch=archs,seed=np.arange(42,48))
for d,ix in [('CMU-MOSEI',slice(128)),('MELD',slice(128,256)),('CMU-MOSI',slice(256,None))]:
    y=labels[ix]
    nd=1 if d=='CMU-MOSI' else 2
    q=probs[:,:,:,:nd,ix]
    for (i,j,k,h) in np.ndindex(q.shape[:4]):
        p=q[i,j,k,h]
        sc=b.scores(y,p)
        records.append(dict(dataset=d,arch=archs[i],seed=42+j,method=arms[k],draw=h+1,
                       **{c:100*sc[c] for c in ['uar','macro_f1','acc2','ece']},auc=100*roc_auc_score(y,p[:,1])))
    hit=(q.argmax(-1)==y).mean(3)
    groups,g=np.unique(sources[ix],return_inverse=True)
    n=len(groups)
    rng=np.random.default_rng(1027)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in (0,1)]
    for method,control in [(v,'base') for v in methods]+[('high',v) for v in methods[1:]]:
        delta=100*(hit[:,:,arms.index(method)]-hit[:,:,arms.index(control)]).mean(0)
        draws=[];pts=[]
        for c in [0,1]:
            sel=y==c
            h=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in delta])
            draws.append(((w@h.T)*u).sum(1)/den[c])
            pts.append(delta[:,sel].mean())
        lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
        effects.append(dict(dataset=d,method=method,control=control,delta=np.mean(pts),low=lo,high=hi,negative=pts[0],positive=pts[1]))
mm=pd.DataFrame(records);ee=pd.DataFrame(effects)
mm.to_csv(R/'drop_probe_metrics.csv',index=False)
ee.to_csv(R/'drop_probe_effects.csv',index=False)
for r in ee.itertuples():
    sub=mm[mm.dataset==r.dataset]
    np.testing.assert_allclose(r.delta,sub[sub.method==r.method].uar.mean()-sub[sub.method==r.control].uar.mean(),atol=1e-6)
print(ee.round(3).to_string(index=False))
