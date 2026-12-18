from paired_train import np,torch,b,root,R,methods as paired
from orient_train import methods as orient
import pandas as pd
z=np.load(root/'experiments/mosi_speech/projected.npz')
ref=np.load(R/'mosi_transfer.npz')
ids,y,g=z['ids'],z['label'],z['source']
for k,v in [('sample_id',ids),('source',g),('label',y)]:np.testing.assert_array_equal(ref[k],v)
inp=b.Inputs(*[{str(j):z[k][:,j].copy() for j in range(z[k].shape[1])} for k in ['text','audio','vision']],torch.device('cpu'))
conditions={'clean':'000','asr':'001','mask':'101','audio':'111','text':'102','joint':'112','unmasked_noise':'012'}
np.testing.assert_array_equal(list(conditions),ref['condition'])
names=['base']+paired+orient
P=np.empty((2,6,len(names),7,len(y),2),np.float32)
rows=[]
for i,arch in enumerate(ref['arch']):
    for j,s in enumerate(ref['seed']):
        for k,m in enumerate(names):
            folder='mosi_models' if k==0 else 'paired_runs' if m in paired else 'orient_runs'
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/folder/f'{arch}_{s}_{m}.pt',map_location='cpu',weights_only=True))
            for h,(c,v) in enumerate(conditions.items()):
                p=b.infer(net,inp,np.arange(len(y)),tuple(v))
                P[i,j,k,h]=p
                val=b.scores(y,p)
                if not h:clean=val['uar']
                rows.append(dict(arch=arch,seed=s,method=m,condition=c,gap=100*(clean-val['uar']),**{q:100*val[q] for q in ['uar','macro_f1','acc2','ece']}))
        print(arch,s)
np.testing.assert_allclose(P[:,:,0],ref['probabilities'][:,:,0],atol=1e-5)
np.testing.assert_allclose(P.sum(-1),1,atol=1e-6)
pd.DataFrame(rows).to_csv(R/'transfer_asr_metrics.csv',index=False)
np.savez_compressed(R/'transfer_asr.npz',p=P,method=names,condition=list(conditions),arch=ref['arch'],seed=ref['seed'],ids=ids,label=y,source=g)
hits=(P.argmax(-1)==y).mean(0)
_,idx,count=np.unique(z['hashes'][:,0],return_index=True,return_counts=True)
assert len(idx)==655
duplicate=np.flatnonzero(z['hashes'][:,0]==z['hashes'][idx[count==2][0],0])
rows=[]
for skip in [-1,*duplicate]:
    mask=np.arange(len(y))!=skip
    groups,group=np.unique(g[mask],return_inverse=True)
    n=len(groups)
    rng=np.random.default_rng(88471)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    label=y[mask]
    den=[w@np.bincount(group[label==c],minlength=n) for c in [0,1]]
    valid=(den[0]>0)&(den[1]>0)
    for m,control in [(m,'base') for m in names]+[('single','isotropic')]:
        delta=100*(hits[:,names.index(m)]-hits[:,names.index(control)])
        for metric,x in [('clean',delta[:,0]),('joint',delta[:,5]),('masked gap reduction',delta[:,5]-delta[:,2])]:
            pts=[];draws=[]
            for c in [0,1]:
                a=x[:,mask][:,label==c]
                pts.append(a.mean(1))
                wt=w@np.stack([np.bincount(group[label==c],weights=v,minlength=n) for v in a],1)
                draws.append((wt*u).sum(1)[valid]/den[c][valid])
            lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
            v=np.mean(pts,0)
            rows.append(dict(excluded=skip,method=m,control=control,metric=metric,delta=v.mean(),low=lo,high=hi,positive_seeds=(v>0).sum()))
df=pd.DataFrame(rows)
df.to_csv(R/'transfer_asr_effects.csv',index=False)
print(df[df.method=='single'].round(3).to_string(index=False))
