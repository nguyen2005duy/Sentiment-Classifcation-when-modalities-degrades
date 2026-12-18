"""CPU classifier-only cost, excluding ASR and input encoding, paired alternating order."""
from utility_grad import prep,R,torch,b,np
import pandas as pd,time
z,t,u,a,v=prep('holdout')
fit=np.load(R/'utility_fit.npz')
d=fit['delta'].reshape(-1,256)
C=torch.from_numpy((d.T@d/len(d)).astype('float32'))
params=[torch.from_numpy(fit['utility_'+k]).float() for k in ['mean','scale','coef','bias']]
mu,std,coef,bias=params
inp=b.Inputs({'t':t[:,1].copy()},{'a':a[:,1].copy()},{'v':v},torch.device('cpu'))
rows=[]
for arch in ['TMC','Softmax']:
    for seed in range(42,48):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
        net.eval().requires_grad_(False)
        x,*rest=inp.batch(np.arange(128),'v','a','t')
        def run(extra):
            q=net(x.detach().requires_grad_(extra),*rest)['probs'] if not extra else None
            if not extra:return torch.topk(-abs(q[:,1]-.5),32).indices
            t0=x.detach().requires_grad_(True)
            q=net(t0,*rest)['probs']
            m=q[:,1].log()-q[:,0].log()
            g=torch.autograd.grad(m.sum(),t0)[0]
            s=((g@C)*g).sum(1).clamp(min=0).sqrt()+1e-7
            f=torch.stack([m.abs(),s.log(),torch.log1p(m.abs()/s)],1)
            pred=torch.softmax(((f-mu)/std)@coef.T+bias,1)
            return torch.topk(pred[:,2]-pred[:,0],32).indices
        for rep in range(23):
            for extra in [bool(rep%2),not bool(rep%2)]:
                start=time.perf_counter_ns()
                chosen=run(extra)
                elapsed=(time.perf_counter_ns()-start)/1e6
                if rep>=3:rows.append(dict(arch=arch,seed=seed,rep=rep,method='utility' if extra else 'confidence',batch=128,ms=elapsed))
out=pd.DataFrame(rows)
out.to_csv(R/'utility_cost.csv',index=False)
print(out.groupby(['arch','method']).ms.median())
