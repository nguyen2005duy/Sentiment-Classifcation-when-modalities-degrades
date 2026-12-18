"""Post hoc half-amplitude and half-probability controls, without tuning on test."""
from train_directional import b,cache,R,torch,np
import pandas as pd
z=np.load(R/'replication.npz')
d=np.load(cache)
idx={sid:i for i,sid in enumerate(d['ids'])}
ix=np.array([idx[v] for v in z['ids']])
inp=b.Inputs({k:d['t_'+k][ix] for k in ['reference','whisper']},
             {k:z['acoustic'][:,i].copy()*.5 for i,k in enumerate(['white','speech'])},
             {'s1':d['v_s1'][ix]},torch.device('cpu'))
parts=[]
for arch in z['arch']:
    for seed in z['seed']:
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',weights_only=True,map_location='cpu'))
        parts.append(np.stack([b.infer(net,inp,np.arange(len(ix)),('s1',a,t)) for t in ['reference','whisper'] for a in ['white','speech']]))
half=np.stack(parts).reshape(2,6,2,2,len(ix),2)
np.savez_compressed(R/'attenuation.npz',ids=z['ids'],p=half)
p=z['p'][:,:,:,:,1:]
methods=['base','contrast','speech','span','muted','half','mixture']
arr=np.stack([p[:,:,0],p[:,:,1],p[:,:,3],p[:,:,4],p[:,:,6],half,(p[:,:,0]+p[:,:,6])/2],axis=2)
np.testing.assert_allclose(arr.sum(-1),1,atol=1e-6)
rows=[]
for ds in np.unique(z['dataset']):
    sel=z['dataset']==ds
    y=z['label'][sel]
    n=len(y)
    assert n==len(set(z['source'][sel]))
    rng=np.random.default_rng(57120)
    g=np.unique(z['source'][sel],return_inverse=True)[1]
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)[:,g]
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w[:,y==c].sum(1) for c in [0,1]]
    for j,text in enumerate(z['text']):
        q=arr[:,:,:,j][:,:,:,:,sel]
        pred=q.argmax(-1)
        hits=pred==y
        vals={'drift':pred[:,:,:,1]-pred[:,:,:,0],'probability shift':abs(q[:,:,:,1,:,1]-q[:,:,:,0,:,1]),
              'switch':pred[:,:,:,1]!=pred[:,:,:,0],'mean UAR':hits.mean(3),'both correct':hits.all(3)}
        for key,v in vals.items():
            a=100*v.astype(float).mean(0)
            for i,m in enumerate(methods):
                score=[];pts=[];draws=[]
                for c in [0,1]:
                    s=y==c;delta=a[:,1,s]-a[:,i,s]
                    pts.append(delta.mean());score.append(a[:,i,s].mean())
                    draws.append(((w[:,s]@delta.T)*u).sum(1)/den[c])
                lo,hi=np.quantile(np.mean(draws,0),[.025,.975])
                rows.append(dict(dataset=ds,text=text,control=m,metric=key,score=np.mean(score),contrast_minus_control=np.mean(pts),low=lo,high=hi))
df=pd.DataFrame(rows)
old=pd.read_csv(R/'replication_effects.csv')
same=df.merge(old,left_on=['dataset','text','control','metric'],right_on=['dataset','text','method','metric'],validate='one_to_one')
np.testing.assert_allclose(same.score_x,same.score_y,atol=1e-5)
df.to_csv(R/'attenuation.csv',index=False)
print(df[(df.control.isin(['half','mixture']))&df.metric.isin(['switch','mean UAR','both correct'])].round(2).to_string(index=False))
