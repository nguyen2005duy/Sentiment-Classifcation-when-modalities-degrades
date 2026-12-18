from pathlib import Path
import json,time,pandas as pd,numpy as np
from sklearn.metrics import f1_score,balanced_accuracy_score
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
z=np.load(R/'offset.npz')
assert len(set(z['source']))==586
assert list(z['method'])==['base','median','offset','mean','embedding','no_text','three_mean','neutral','base_av']
p=z['p']
assert np.isfinite(p).all() and p.min()>=0
np.testing.assert_allclose(p.sum(-1),1)
np.testing.assert_allclose(p[:,:,1],np.median(p[:,:,[0,2,5]],2))
np.testing.assert_allclose(p[:,:,3],p[:,:,[0,2]].mean(2))
np.testing.assert_allclose(p[:,:,6],p[:,:,[0,2,5]].mean(2))
pred=p.argmax(-1)
np.testing.assert_array_equal(pred[:,:,1],np.where(pred[:,:,0]==pred[:,:,2],pred[:,:,0],pred[:,:,5]))
np.testing.assert_array_equal(pred[:,:,3],pred[:,:,7])
m=pd.read_csv(R/'offset_metrics.csv')
e=pd.read_csv(R/'offset_effects.csv')
t=pd.read_csv(R/'offset_ties.csv')
a=pd.read_csv(R/'offset_audit.csv')
old=pd.read_csv(R/'joint_speech_audit.csv')
assert len(m)==648 and len(e)==128 and len(t)==18 and len(a)==1758
for name,key in zip(z['noise'],['orig','white','speech']):
    sub=a[a.noise==name]
    np.testing.assert_array_equal(sub.sha,old['hash_'+key])
    np.testing.assert_array_equal(sub.errors,old['err_'+key])
for ds in np.unique(z['dataset']):
    ix=z['dataset']==ds
    y=z['label'][ix]
    tab=m[m.dataset==ds].set_index(['arch','seed','method','condition'])
    for i,j,k,h in np.ndindex(pred.shape[:4]):
        out=pred[i,j,k,h,ix]
        q=p[i,j,k,h,ix].max(-1)
        correct=out==y
        ece=sum(abs((correct-q)[(q>lo)&(q<=hi)].sum()) for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))/len(q)
        row=tab.loc[(z['arch'][i],42+j,z['method'][k],z['noise'][h])]
        np.testing.assert_allclose([row.uar,row.macro_f1,row.acc2,row.ece],100*np.array([balanced_accuracy_score(y,out),f1_score(y,out,average='macro'),correct.mean(),ece]),atol=1e-6)
    score=e[(e.dataset==ds)&(e.control=='base')].pivot(index='method',columns='metric',values='score')
    np.testing.assert_allclose(score.joint,score.both+score.switch/2)
    sub=t[t.dataset==ds].set_index('method')
    np.testing.assert_allclose(sub.loc['median','delta']*sub.loc['median','disagreement']/100,score.loc['median','joint']-score.loc['mean','joint'],atol=1e-7)
    for row in e[e.dataset==ds].itertuples():
        np.testing.assert_allclose(row.delta,score.loc[row.method,row.metric]-score.loc[row.control,row.metric],atol=1e-7)
repeat=[]
for i in range(0,576,72):
    name=f'decode_{i:04}.json'
    path=root/'experiments/offset_repeat'/name
    for _ in range(600):
        if path.exists():break
        time.sleep(1)
    left,right=[json.loads(p.read_text()) for p in [root/'experiments/joint_speech'/name,path]]
    assert len(left)==len(right)==8
    for l,r in zip(left,right):
        assert l['sid']==r['sid'] and l['hashes']==r['hashes']
        for h,noise in enumerate(z['noise']):
            repeat.append(dict(batch=i,sid=l['sid'],noise=noise,same=int(l['text'][h]==r['text'][h])))
pd.DataFrame(repeat).to_csv(R/'offset_repeat.csv',index=False)
print('648 score rows, 128 contrasts and 1758 waveform hashes verified. Exact repeat matches',sum(r['same'] for r in repeat),'of',len(repeat))
