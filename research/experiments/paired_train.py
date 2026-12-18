from train_directional import b,cache,root,R,torch,np,json,sys,subprocess,SimpleNamespace
from anchor_train import views
import csv,hashlib
dest=R/'paired_runs'
dest.mkdir(exist_ok=True)
methods=['shared','difference','mismatch','repeat','single','isotropic']
def setup(report=False):
    with np.load(cache) as d:
        ids,fit=d['ids'],d['fit']
    with b.MANIFEST.open() as f:
        man={r['sample_id']:b.source_group(r) for r in csv.DictReader(f) if r['source_dataset'] in ['CMU-MOSEI','MELD']}
    groups=np.array([man[k] for k in ids])
    z=np.load(root/'experiments/paired_training/train.npz')
    assert set(z['ids'])<=set(ids[fit]) and len(set(z['ids']))==256
    g=np.array([man[k] for k in z['ids']])
    rng=np.random.default_rng(5091)
    for _ in range(100000):
        idx=rng.permutation(len(g))
        if (g!=g[idx]).all():break
    assert (g!=g[idx]).all()
    o,w,r,s=z['x'].astype(float).transpose(1,0,2)
    w,r,s=w-o,r-o,s-o
    energy=lambda x:(x*x).sum(1).mean()
    bank=dict(zip(methods,[(w+s)/2,(w-s)/2,(w+s[idx])/2,(w+r)/2,w,rng.normal(size=w.shape)]))
    if report:
        with (R/'paired_bank.csv').open('w') as f:
            out=csv.writer(f)
            out.writerow(['name','raw_energy','alignment_with_white','sources'])
            for k,x in dict(bank,speech=s,shuffled=s[idx],white2=r).items():
                out.writerow([k,energy(x),(x*w).sum(1).mean()/np.sqrt(energy(x)*energy(w)),len(set(g))])
    return groups,g,g[idx],{k:torch.tensor(x*np.sqrt(energy(w)/energy(x)),dtype=torch.float32) for k,x in bank.items()}
class Policy:
    def __init__(self,seed,m,data):
        self.groups,self.g,self.h,bank=data
        self.bank=bank[m]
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
        return (t+torch.from_numpy(sign)*self.bank[j])*keep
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
        setup(True)
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]) for s in range(42,48)]
        codes=[j.wait() for j in jobs]
        if any(codes):raise RuntimeError(codes)
