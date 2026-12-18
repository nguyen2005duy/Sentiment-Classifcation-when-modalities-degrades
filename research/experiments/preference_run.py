from repair_run import inputs,E,b,R,np,torch,sys,subprocess,pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.special import expit
from repair_analysis import sources
def fit(x):
    d=(x[:,0,None]-x[:,1:]).reshape(-1,256)
    rms=np.maximum(np.sqrt((d*d).mean(0)),1e-8)
    model=LogisticRegression(fit_intercept=False,max_iter=2000).fit(np.vstack([d,-d])/rms,np.repeat([1,0],len(d)))
    return model.coef_[0]/rms
def train():
    data=np.load(E/'paired_training/train.npz')
    bank=np.load(E/'shared_speech/projected.npz')
    np.testing.assert_array_equal(data['ids'],bank['ids'][256:])
    assert set(data['ids'])<=set(np.load(R/'submission_benchmark.npz')['fit_ids'])
    x=data['x'].astype(float)
    margins=np.empty(x.shape[:2])[:,1:]
    for i,j in GroupKFold(5).split(x,groups=bank['source'][256:]):
        margins[j]=(x[j,0,None]-x[j,1:])@fit(x[i])
    a=x.reshape(-1,256);std=a.std(0).clip(1e-8)
    absolute=LogisticRegression(max_iter=2000,class_weight='balanced').fit((a-a.mean(0))/std,np.tile([1,0,0,0],len(x))).coef_[0]/std
    np.savez(R/'preference_fit.npz',ids=data['ids'],pair=fit(x),absolute=absolute,oof=margins)
    print('OOF incl half ties',((margins>0)+.5*(margins==0)).mean(0))
def prepare(src):
    z,t,a,v=inputs(src)
    g=np.load(E/({'beam':'offset_speech','holdout':'holdout_speech','alignment_mosi':'alignment_mosi'}[src])/'projected.npz')
    np.testing.assert_array_equal(g['ids'],z['ids'])
    s=g['t'] if src=='beam' else g['t'][:,:,1]
    fit=np.load(R/'preference_fit.npz')
    assert set(z['ids']).isdisjoint(fit['ids'])
    diff=s.astype(float)-t
    w=expit(diff@fit['pair'])
    norm=np.sign(np.linalg.norm(s,axis=-1)-np.linalg.norm(t,axis=-1))
    weights=np.stack([np.full_like(w,.5),w,1-w,expit(diff@fit['absolute']),.5+.5*norm])
    H=t.shape[1]
    T={f'{k}_{h}':(t[:,h]+u[:,h,None]*diff[:,h]).astype('float32') for k,u in enumerate(weights) for h in range(H)}
    inp=b.Inputs(T,{str(h):a[:,h].copy() for h in range(H)},{'mask':v},torch.device('cpu'))
    return z,inp,weights
def worker(seed):
    for src in sources:
        z,inp,w=prepare(src)
        H=w.shape[2]
        for i,arch in enumerate(z['arch']):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            p=np.empty((len(w),H,len(z['ids'])))
            for k,h in np.ndindex(len(w),H):
                x=b.infer(net,inp,np.arange(len(z['ids'])),('mask',str(h),f'{k}_{h}')).astype(float)
                p[k,h]=x[:,1]/x.sum(1)
            np.testing.assert_allclose(p[0],z['p'][i,seed-42,1,-H:,:,1],atol=2e-6)
            np.savez_compressed(R/f'preference_{src}_{arch}_{seed}.npz',p=p,w=w[1],ids=z['ids'])
        print(src,seed)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:
        train()
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]) for s in range(42,48)]
        assert all(code==0 for code in [j.wait() for j in jobs])
