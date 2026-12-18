from train_directional import b,cache,root,R,torch,np,json,sys,subprocess,SimpleNamespace
from anchor_train import views
import csv,hashlib
from paired_train import setup
dest=R/'orient_runs'
dest.mkdir(exist_ok=True)
methods=['inward','outward','coordinate','randomaxis']
def axes():
    with np.load(cache) as d:
        ids,fit=d['ids'],d['fit']
        donors=np.load(root/'experiments/paired_training/train.npz')['ids']
        f=fit[~np.isin(ids[fit],donors)]
        assert len(f)==6222
        t,y=d['t_reference'][f].astype(float),d['y'][f]
    neg,pos=[t[y==i].mean(0) for i in [0,1]]
    unit=lambda v:torch.tensor(v/np.linalg.norm(v),dtype=torch.float32)
    return torch.tensor((neg+pos)/2,dtype=torch.float32),unit(pos-neg),unit(np.random.default_rng(8821).normal(size=len(pos)))
class Policy:
    def __init__(self,seed,m,data):
        self.groups,self.g,self.h,bank=data
        self.bank=bank['shared']
        self.m=m
        self.center,v,q=axes()
        self.axis=q if m=='randomaxis' else v
        self.rng=np.random.default_rng(seed+934)
        self.digest=hashlib.sha256()
        self.count=0
    def __call__(self,t,keep,ix,view):
        if not view:return t*keep
        recipient=self.groups[ix]
        j=self.rng.integers(len(self.g),size=len(ix))
        while True:
            bad=(recipient==self.g[j])|(recipient==self.h[j])
            if not bad.any():break
            j[bad]=self.rng.integers(len(self.g),size=bad.sum())
        sign=self.rng.choice([-.5,.5],size=(len(ix),1)).astype('float32')
        for x in (ix,j,sign,keep.numpy()):self.digest.update(x.tobytes())
        self.count+=len(ix)
        donor=self.bank[j]
        component=(donor@self.axis)[:,None]
        side=((t-self.center)@self.axis)[:,None]
        signed=torch.where(side*component>0,-.5,.5)
        if self.m=='outward':signed=-signed
        if self.m=='coordinate':donor=component*self.axis
        return (t+signed*donor)*keep
def train(seed):
    data=setup()
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    with np.load(cache) as d:
        y,emo,fit,val,test=[d[k] for k in ['y','emo','fit','val','test']]
        raw=[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav']
        ids=d['ids'][test]
    inp=b.Inputs(*raw,torch.device('cpu'))
    for arch in ['TMC','Softmax']:
        for m in methods:
            path=dest/f'{arch}_{seed}_{m}.npz'
            if path.exists() and path.with_suffix('.pt').exists():continue
            args.text_policy=q=Policy(seed,m,data)
            model=b.train_model(arch,seed,inp,fit,val,y,emo,args)
            assert q.count==len(fit)*12
            p=np.stack([b.infer(model,inp,test,c) for c in views])
            with np.load(R/'directional_runs'/f'{arch}_{seed}_base.npz') as ref:
                np.testing.assert_array_equal(ids,ref['sample_id'])
                torch.save(model.state_dict(),path.with_suffix('.pt'))
                np.savez_compressed(path,sample_id=ids,condition=ref['condition'],probabilities=p,seed=seed,method=m,arch=arch,digest=q.digest.hexdigest())
            print('Saved',path.name)
if __name__=='__main__':
    if len(sys.argv)>1:train(int(sys.argv[1]))
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]) for s in range(42,48)]
        codes=[j.wait() for j in jobs]
        if any(codes):raise RuntimeError(codes)
