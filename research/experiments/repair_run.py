"""Train-only restoration direction and fixed workload allocation."""
from train_directional import root,R,b,torch,np,cache
from pathlib import Path
import pandas as pd,sys,subprocess
E=root/'experiments'
dest=R/'repair_runs'
dest.mkdir(exist_ok=True)
def train():
    data=np.load(E/'paired_training/train.npz')
    ref=np.load(R/'submission_benchmark.npz')
    assert set(data['ids'])<=set(ref['fit_ids'])
    assert set(data['ids']).isdisjoint(np.r_[ref['calibration_ids'],ref['validation_ids'],ref['sample_id']])
    x=data['x'].astype(float)
    y=x[:,0];noisy=x[:,1:].reshape(-1,256)
    target=np.repeat(y,3,axis=0)
    mean=noisy.mean(0);z=noisy-mean;gram=z.T@z
    penalty=np.trace(gram)/256
    idx=np.random.default_rng(52461).permutation(len(y))
    while np.any(idx==np.arange(len(y))):idx=np.random.default_rng(int(idx[0])+int(idx[1])*300+1827).permutation(len(y))
    def ridge(q):return np.linalg.solve(gram+penalty*np.eye(256),z.T@(q-noisy))
    np.savez(R/'repair_fit.npz',mean=mean,center=y.mean(0),ridge=ridge(target),mismatch=ridge(np.repeat(y[idx],3,0)),penalty=penalty,ids=data['ids'],perm=idx)
    print('training only',x.shape,penalty)
def inputs(src):
    z=np.load(R/f'{src}.npz')
    if src=='beam':
        d=np.load(E/'paired_training/test.npz')
        g=np.load(E/'offset_matched/projected.npz')
        np.testing.assert_array_equal(g['ids'],z['ids'])
        t,a,v=g['t'],d['a'],d['v']
    elif src=='holdout':
        d=np.load(E/'holdout_speech/projected.npz')
        t,a,v=d['t'][:,:,0],d['a'],d['v']
    else:
        d=np.load(E/'mosi_speech/projected.npz')
        g=np.load(E/'alignment_mosi/projected.npz')
        np.testing.assert_array_equal(g['ids'],z['ids'])
        t,a,v=g['t'][:,:,0],d['audio'],d['vision'][:,1]
    np.testing.assert_array_equal(d['ids'],z['ids'])
    return z,t,a,v
def prepare(src):
    z,t,a,v=inputs(src)
    fit=np.load(R/'repair_fit.npz')
    assert set(z['ids']).isdisjoint(fit['ids'])
    raw=t.astype(float)
    shift=fit['center']-fit['mean']
    proposals=[raw]+[raw+.5*((raw-fit['mean'])@fit[key]+shift) for key in ['ridge','mismatch']]+[(raw+fit['center'])/2]
    T={f'{k}_{h}':value[:,h].astype('float32') for k,value in enumerate(proposals) for h in range(t.shape[1])}
    inp=b.Inputs(T,{str(h):a[:,h].copy() for h in range(t.shape[1])},{'mask':v},torch.device('cpu'))
    return z,inp,t.shape[1]
def worker(seed):
    for src in ['beam','holdout','alignment_mosi']:
        z,inp,H=prepare(src)
        for i,arch in enumerate(z['arch']):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            p=np.empty((4,H,len(z['ids'])))
            for k,h in np.ndindex(4,H):
                x=b.infer(net,inp,np.arange(len(z['ids'])),('mask',str(h),f'{k}_{h}')).astype(float)
                p[k,h]=x[:,1]/x.sum(1)
            np.testing.assert_allclose(p[0],z['p'][i,seed-42,0,-H:,:,1],atol=1e-6)
            np.savez_compressed(dest/f'{src}_{arch}_{seed}.npz',p=p,ids=z['ids'],seed=seed,arch=arch)
            print(src,arch,seed)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:
        train()
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]) for s in range(42,48)]
        assert all(code==0 for code in [j.wait() for j in jobs])
