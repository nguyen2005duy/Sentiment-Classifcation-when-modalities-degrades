"""Control for score compression with train-only temperatures and rank-based changes."""
from train_directional import b,R,cache,torch,np,root
from scipy.special import expit
from scipy.stats import rankdata
from scipy.optimize import minimize_scalar
import pandas as pd
from pathlib import Path
z=np.load(R/'severity.npz')
a=np.load(cache)
ref=np.load(R/'submission_benchmark.npz')
ids=a['ids'];lookup={k:i for i,k in enumerate(ids)}
cal=np.array([lookup[k] for k in ref['calibration_ids']])
assert not set(cal)&set(a['fit']) and not set(cal)&set(a['test']) and not set(ids[cal])&set(z['ids'])
inp=b.Inputs(*[{k[2:]:a[k] for k in a.files if k.startswith(prefix+'_')} for prefix in 'tav'],torch.device('cpu'))
def logodds(q):return np.diff(np.log(np.maximum(q.astype(float),1e-8)),axis=-1)[...,0]
def score(logits,y):return np.mean(np.logaddexp(0,logits)-logits*y)
scales=[];rows=[];sharp=[];temp=[]
for i,arch in enumerate(z['arch']):
    for j,s in enumerate(z['seed']):
        T=[];SD=[]
        for k,m in enumerate(z['method']):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            folder='mosi_models' if m=='base' else 'drift_runs'
            net.load_state_dict(torch.load(R/folder/f'{arch}_{s}_{m}.pt',weights_only=True,map_location='cpu'))
            log=logodds(b.infer(net,inp,cal,('clean','clean','reference')))
            opt=minimize_scalar(lambda l:score(log/np.exp(l),a['y'][cal]),bounds=(-3.,3.),method='bounded')
            assert opt.success
            t=np.exp(opt.x);T.append(t);SD.append(log.std())
            scales.append(dict(arch=arch,seed=s,method=m,temperature=t,sd=log.std(),raw_nll=score(log,a['y'][cal]),scaled_nll=opt.fun))
        sharp.append(SD);temp.append(T)
pd.DataFrame(scales).to_csv(R/'confidence_fit.csv',index=False)
sd=np.array(sharp).reshape(2,6,-1,1,1)
temp=np.array(temp).reshape(2,6,-1,1,1)
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128);y=z['label'][ix]
    src,g=np.unique(z['source'][ix],return_inverse=True);n=len(src)
    rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    for h,snr in enumerate(z['snr']):
        p=z['p'][:,:,:,h,:,ix]
        log=logodds(p)
        values={'raw':p[...,1],'temperature':expit(log/temp),'spread':expit(log*sd[:,:,:1]/sd),
                'rank':rankdata(p[...,1],axis=-1)/len(y)}
        for metric,t in values.items():
            v=100*abs(t[:,:,:,0]-t[:,:,:,1]).astype(float).mean(0)
            for k,m in enumerate(z['method']):
                a1=v[:,k];delta=a1-v[:,0]
                draws=[];pts=[];scores=[]
                for c in (0,1):
                    mask=y==c
                    counts=np.stack([np.bincount(g[mask],weights=r[mask],minlength=n) for r in delta])
                    draws.append(((w@counts.T)*u).sum(1)/den[c])
                    pts.append(delta[:,mask].mean())
                    scores.append(a1[:,mask].mean())
                lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
                rows.append(dict(dataset=d,snr=snr,method=m,metric=metric,average=np.mean(scores),delta=np.mean(pts),low=lo,high=hi))
df=pd.DataFrame(rows)
old=pd.read_csv(R/'severity_effects.csv')
match=df[df.metric=='raw'].merge(old[old.metric=='probability shift'],on=['dataset','snr','method'],validate='one_to_one')
assert len(match)==54
np.testing.assert_allclose(match.delta_x,match.delta_y,atol=1e-6)
df.to_csv(R/'confidence_effects.csv',index=False)
print(df[df.method=='contrast'].pivot(index=['dataset','snr'],columns='metric',values='delta').round(3).to_string())
