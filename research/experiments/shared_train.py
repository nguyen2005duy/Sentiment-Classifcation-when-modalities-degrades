"""Compare equal-exposure paired schedules on physically shared audio and ASR noise."""
from train_directional import b,cache,root,R,partial,margin_loss,SimpleNamespace,seeds
import numpy as np
import sys,subprocess,json,torch
out=R/'shared_runs'
out.mkdir(exist_ok=True)
methods=['base','balanced','brier','original','crossed','matched']
class Schedule:
    def __init__(self,z,method,seed,n):
        self.map=np.full(n,-1)
        self.map[z['ix'][256:]]=np.arange(256)
        self.phase=np.random.default_rng(seed+185).integers(2,size=256)
        self.t,self.a=[torch.tensor(z[k][256:]) for k in ('text','audio')]
        self.method=method
        self.counts=np.zeros((256,3,3),int)
    def begin(self,e):
        self.e=e
    def batch(self,inputs,ix,keep):
        t,a,*rest=inputs.batch(ix,'s1','muffled','whisper')
        j=self.map[ix]
        m=j>=0
        j=j[m]
        u=(self.phase[j]+self.e)%2+1
        v=3-u if self.method=='crossed' else u
        if self.method=='original': u=v=np.zeros_like(u)
        a[m]=self.a[j,u]
        t[m]=self.t[j,v]
        self.counts[j,u,v]+=1
        return t,a,*rest
    def observe(self,*args): pass
    def verify(self):
        expected=np.zeros((3,3),int)
        if self.method=='original': expected[0,0]=12
        elif self.method=='crossed':expected[1,2]=expected[2,1]=6
        else:expected[1,1]=expected[2,2]=6
        assert (self.counts==expected).all()
def train(seed):
    torch.set_num_threads(1)
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    with np.load(cache) as d,np.load(root/'experiments/shared_speech/projected.npz') as z:
        y,emo,fit,val,test=[d[k] for k in ['y','emo','fit','val','test']]
        inp=b.Inputs(*[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav'],torch.device('cpu'))
        ids=d['ids']
        ix=z['ix'][:256]
        assert set(ix)<=set(test) and set(z['ix'][256:])<=set(fit)
        np.testing.assert_array_equal(ids[z['ix']],z['ids'])
        probe=b.Inputs(*[{str(i):z[k][:256,i].copy() for i in range(3)} for k in ['text','audio']],
                        {k:inp.vision[k][ix].numpy() for k in ['clean','s1']},torch.device('cpu'))
        weights=torch.tensor(len(fit)/(2*np.bincount(y[fit])),dtype=torch.float32)
        for arch in ['TMC','Softmax']:
            for method in methods:
                path=out/f'{arch}_{seed}_{method}.npz'
                if path.exists():continue
                args.margin_loss=partial(margin_loss,method,weights=weights) if method in methods[1:3] else None
                args.view_schedule=Schedule(z,method,seed,len(y)) if method in methods[3:] else None
                model=b.train_model(arch,seed,inp,fit,val,y,emo,args)
                if args.view_schedule:args.view_schedule.verify()
                archive=np.stack([b.infer(model,inp,test,c) for c in [('clean','clean','reference'),('s1','muffled','whisper')]])
                if method in methods[:3]:
                    with np.load(R/'directional_runs'/path.name) as ref:
                        np.testing.assert_array_equal(ids[test],ref['sample_id'])
                        np.testing.assert_allclose(archive,ref['probabilities'][[0,7]],atol=1e-4,rtol=1e-4)
                p=np.stack([b.infer(model,probe,np.arange(256),(v,str(a),str(t))) for v in ['clean','s1']
                            for a in range(3) for t in range(3)]).reshape(2,3,3,256,2)
                np.savez_compressed(path,ids=ids[ix],p=p,archive=archive,test=ids[test],seed=seed,arch=arch,method=method)
                print('saved',path.name,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:train(int(sys.argv[1]))
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]) for s in seeds]
        codes=[j.wait() for j in jobs]
        if any(codes):raise RuntimeError(codes)
