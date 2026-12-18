from train_directional import b,cache,R,torch,np,json,sys,subprocess,SimpleNamespace,root
from anchor_train import views
import csv
from scipy.stats import spearmanr
dest=R/'drop_runs'
dest.mkdir(exist_ok=True)
methods=['high','low','coin','norm']
def distance(x,y):
    return 1-(x*y).sum(1)/np.maximum(1e-8,np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
class Drop:
    def __init__(self,seed,method,y,score,norm):
        self.rng=np.random.default_rng(904+seed)
        self.method,self.y,self.score,self.norm=method,y,score,norm
        self.stats=np.zeros(5)
    def __call__(self,t,keep,ix,view):
        if view==0:
            k=self.keep
            original=k[0,:,0].numpy()
            assert np.array_equal(keep[:,0].numpy(),original)
            g=self.y[ix]*4+2*k[1,:,0].numpy().astype(int)+k[2,:,0].numpy().astype(int)
            assigned=original.copy()
            value=(self.norm if self.method=='norm' else self.score)[ix]
            for h in np.unique(g):
                a=self.rng.permutation(np.flatnonzero((g==h)&~original))
                bidx=self.rng.permutation(np.flatnonzero((g==h)&original))
                n=min(len(a),len(bidx))
                a,bidx=a[:n],bidx[:n]
                coin=self.rng.random(n)<.5
                swap=coin if self.method=='coin' else value[a]>value[bidx] if self.method=='low' else value[a]<value[bidx]
                assigned[a[swap]]=True;assigned[bidx[swap]]=False
            np.testing.assert_array_equal(np.bincount(g[~assigned],minlength=8),np.bincount(g[~original],minlength=8))
            self.flag=torch.tensor(assigned[:,None])
            self.stats+=[len(ix),(~assigned).sum(),(assigned!=original).sum(),self.score[ix][~original].sum(),self.score[ix][~assigned].sum()]
        return t*self.flag
    def begin(self,epoch):pass
    def batch(self,inp,ix,keep):return inp.batch(ix,'s1','muffled','whisper')
    def observe(self,*args):pass
    def bind_keep(self,keep):self.keep=keep
def load():
    with np.load(cache) as d:
        y,emo,fit,val,test=[d[k] for k in ['y','emo','fit','val','test']]
        inp=b.Inputs(*[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav'],torch.device('cpu'))
        ids=d['ids']
    t=inp.text['reference'].numpy()
    score,norm=np.zeros(len(y)),np.zeros(len(y))
    score[fit]=distance(t[fit],inp.text['whisper'].numpy()[fit])
    norm[fit]=np.linalg.norm(t[fit],axis=1)
    return y,emo,fit,val,test,inp,ids,score,norm
def worker(s):
    torch.set_num_threads(1)
    y,emo,fit,val,test,inp,ids,score,norm=load()
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    for m in methods:
        for arch in ['TMC','Softmax']:
            path=dest/f'{arch}_{s}_{m}.npz'
            if path.exists():continue
            args.text_policy=Drop(s,m,y,score,norm)
            net=b.train_model(arch,s,inp,fit,val,y,emo,args)
            p=np.stack([b.infer(net,inp,test,c) for c in views])
            torch.save(net.state_dict(),path.with_suffix('.pt'))
            with np.load(R/'directional_runs'/f'{arch}_{s}_base.npz') as f:
                np.testing.assert_array_equal(ids[test],f['sample_id'])
                np.savez_compressed(path,probabilities=p,sample_id=ids[test],condition=f['condition'],method=m,arch=arch,seed=s,stats=args.text_policy.stats)
            print('saved',path.name,args.text_policy.stats)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:
        y,emo,fit,val,test,inp,ids,score,norm=load()
        z=np.load(root/'experiments/shared_speech/projected.npz')
        ix=z['ix'][256:]
        assert set(ix)<=set(fit)
        t=z['text'][256:]
        audit=list(csv.DictReader((R/'shared_audit.csv').open()))[256:]
        np.testing.assert_array_equal(ids[ix],[r['sample_id'] for r in audit])
        endpoints={'draw_disagreement':distance(t[:,1],t[:,2]),'speech_noise_change':(distance(t[:,0],t[:,1])+distance(t[:,0],t[:,2]))/2,
                   'additional_word_errors':np.array([(.5*(int(r['a'])+int(r['b']))-int(r['original']))/max(1,int(r['words'])) for r in audit])}
        with (R/'drop_signal.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['predictor','outcome','spearman'])
            for name,x in [('distance',score[ix]),('norm',norm[ix])]:
                for k,v in endpoints.items():
                    rho=spearmanr(x,v).statistic
                    w.writerow([name,k,rho]);print(name,k,rho)
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]) for s in range(42,48)]
        codes=[j.wait() for j in jobs]
        if any(codes):raise RuntimeError(codes)
