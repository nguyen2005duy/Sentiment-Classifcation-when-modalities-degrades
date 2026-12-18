from lock_data import *
from agree_run import corrections
from protect_run import corrections as protect
import time,pandas as pd
tx=[]
oid,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx)
for ix,k in [(fit,'fit_ids'),(cal,'calibration_ids'),(val,'validation_ids'),(test,'sample_id')]:
    np.testing.assert_array_equal(oid[ix],ref[k])
audit=pd.read_csv(R/'babble_audit.csv')
np.testing.assert_array_equal(audit.sample_id,ids)
bank=np.load(cache/'projected.npz')
np.testing.assert_array_equal(bank['ids'],ids)
old=np.load(R/'babble.npz')
np.testing.assert_array_equal(old['sample_id'],ids)
np.testing.assert_array_equal(old['label'],np.r_[z['label'][:256],mz['label'][mi]])
np.testing.assert_array_equal(old['source'],np.r_[z['source'][:256],mz['source'][mi]])
np.testing.assert_array_equal(z['dataset'][:256],np.repeat(['CMU-MOSEI','MELD'],128))
for src in ['beam','holdout','utility']:
    assert set(old['source']).isdisjoint(np.load(R/f'coupling_{src}.npz')['source'])
assert set(old['source'][256:])<=set(np.load(R/'coupling_alignment_mosi.npz')['source'])
assert set(' '.join(audit.donors).split())<=set(ref['fit_ids'])
raw=[]
for start in range(0,384,24):
    path=dest/f'text_{start:04}.npz'
    for _ in range(3600):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as f:
        np.testing.assert_array_equal(f['ids'],ids[start:start+24])
        np.testing.assert_array_equal(f['hashes'],audit.hashes.to_numpy()[start:start+24])
        raw.append(f['x'])
    print('verified',start+24)
sc,pc=tx
text=pc.transform(sc.transform(np.concatenate(raw).reshape(-1,2181))).reshape(384,4,256).astype('float32')
X,Y,L,U=text.transpose(1,0,2)
T={k:q.copy() for k,q in [('first',X),('second',Y),('mid',(X+Y)/2),('beam',(L+U)/2),('archived',bank['text'])]}
A=bank['audio'][:,None]
V=np.concatenate([v['s1'][z['ix'][:256]],mz['vision'][mi,1]])
views,score,_=corrections(A,np.load(R/'agree_fit.npz'))
pv,_,_=protect(A,np.load(R/'protect_fit.npz'))
f=np.load(R/'coupling_shift_fit.npz')
prev=A-((A-f['mean'])@f['dual'][:,1,None]).clip(0,1)*f['U'][1]
audio=dict(zip(['observed','agree','low','high','strong','simple','random_space'],views))
audio.update(protect=pv[1],length=pv[6],previous=prev,reference=np.concatenate([z['audio'][:256,0],mz['audio'][mi,0]])[:,None])
inp=b.Inputs(T,{k:q[:,0].astype('float32') for k,q in audio.items()},{'v':V},torch.device('cpu'))
modes={k:(k,'observed') for k in ['first','second','beam','archived']}
modes.update({k:('mid',k) for k in audio})
modes['mute']=('mid',None)
p=np.empty((2,6,len(modes),384))
for i,arch in enumerate(old['arch']):
    for j,s in enumerate(old['seed']):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',map_location='cpu',weights_only=True))
        for k,(tt,aa) in enumerate(modes.values()):
            x=b.infer(net,inp,np.arange(384),('v',aa,tt)).astype(float)
            p[i,j,k]=x[:,1]/x.sum(1)
    print(arch)
np.testing.assert_allclose(p[:,:,list(modes).index('archived')],old['p'][:,:,0,3,:,1],atol=1e-5)
assert np.isfinite(p).all()
np.savez_compressed(R/'lock_predictions.npz',p=p,method=list(modes),score=score[:,0],ids=ids,label=old['label'],source=old['source'],dataset=np.repeat(['CMU-MOSEI','MELD','CMU-MOSI'],128),arch=old['arch'],seed=old['seed'])
