from enhance_data import dest,time,json,np,man,transfer,R
from repair_run import inputs,b,torch
from run_real_masked_asr_eval_gpu import normalize_text
from run_paired_whisper_wer import Levenshtein
import pandas as pd
tx=[]
ids,_,_,_,_,fit,cal,val,test,*_=b.load_data(text_transform=tx)
ref=np.load(R/'submission_benchmark.npz')
for ix,k in [(fit,'fit_ids'),(cal,'calibration_ids'),(test,'sample_id'),(val,'validation_ids')]:
    np.testing.assert_array_equal(ids[ix],ref[k])
raw=[];allrows=[]
for start in range(0,1584,24):
    path=dest/f'text_{start:04}.npz'
    for _ in range(7200):
        if path.exists():break
        time.sleep(1)
    group=sum([json.loads((dest/f'decode_{i:04}.json').read_text()) for i in range(start,start+24,8)],[])
    with np.load(path) as f:
        np.testing.assert_array_equal(f['ids'],[r['sid'] for r in group])
        np.testing.assert_array_equal(f['hashes'],[r['enhanced_sha'] for r in group])
        raw.append(f['x'])
    allrows+=group
    print('verified',start+24)
raw=np.concatenate(raw)
assert raw.shape==(4096,2181)
X=tx[1].transform(tx[0].transform(raw)).astype('float32')
assert np.isfinite(X).all()
audit=[]
pos=0
for src,key,H in [('holdout','holdout',3),('beam','alignment',3),('alignment_mosi','alignment_mosi',2)]:
    z,t,a,v=inputs(src)
    n=len(t)
    old=pd.read_csv(R/f'{key}_audit.csv')
    if src=='beam':
        off=pd.read_csv(R/'offset_audit.csv')
        np.testing.assert_array_equal(off.sha,old.sha)
        first,shift=old.shift_errors,off.shift_errors
    elif src=='holdout':first,shift=old.greedy,old['shift']
    else:first,shift=old.errors,old.shifted_errors
    block=allrows[pos:pos+n*H]
    np.testing.assert_array_equal([r['sid'] for r in block],np.repeat(z['ids'],H))
    np.testing.assert_array_equal([r['h'] for r in block],np.tile(np.arange(H),n))
    np.testing.assert_array_equal([r['sha'] for r in block],old.sha)
    for j,r in enumerate(block):
        i,h=divmod(j,H)
        ds=z['dataset'][i] if H==3 else 'CMU-MOSI'
        target=normalize_text(man[r['sid']]['transcript'] if H==3 else transfer.rows[i]['text'])
        assert len(target)==old.words.iloc[j]
        audit.append(dict(split=src,dataset=ds,condition=['original','white','speech'][h],words=len(target),first=first.iloc[j],shift=shift.iloc[j],enhanced=Levenshtein.distance(target,normalize_text(r['text'])),**{k:v for k,v in r.items() if k!='text'}))
    e=X[pos:pos+n*H].reshape(n,H,256)
    pos+=n*H
    T={str(k)+str(h):x[:,h].copy() for k,x in enumerate([t,(t+e)/2,e]) for h in range(H)}
    inp=b.Inputs(T,{str(h):a[:,h].copy() for h in range(H)},{'mask':v},torch.device('cpu'))
    p=np.empty((2,6,3,H,n))
    for i,arch in enumerate(z['arch']):
        for j,seed in enumerate(z['seed']):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            for k,h in np.ndindex(3,H):
                out=b.infer(net,inp,np.arange(n),('mask',str(h),str(k)+str(h))).astype(float)
                p[i,j,k,h]=out[:,1]/out.sum(1)
    np.testing.assert_allclose(p[:,:,0],z['p'][:,:,0,-H:,:,1],atol=2e-6)
    flat=np.array([r['flat'] for r in block]).reshape(n,H).T
    np.savez_compressed(R/f'enhance_{src}.npz',ids=z['ids'],p=p,flat=flat)
    print('inferred',src)
assert pos==4096
pd.DataFrame(audit).to_csv(R/'enhance_audit.csv',index=False)
