from pathlib import Path
import json,time,pandas as pd,numpy as np
from sklearn.metrics import f1_score,balanced_accuracy_score
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
z=np.load(R/'alignment.npz')
assert len(set(z['source']))==586
assert list(z['method'])==['matched','blend','shift','mean','archived','repeat_blend','archive_shift','repeat_mean']
p=z['p']
assert np.isfinite(p).all() and p.min()>=0
np.testing.assert_allclose(p.sum(-1),1)
np.testing.assert_allclose(p[:,:,3],p[:,:,[0,2]].mean(2))
np.testing.assert_allclose(p[:,:,7],p[:,:,[0,4]].mean(2))
pred=p.argmax(-1)
m=pd.read_csv(R/'alignment_metrics.csv')
e=pd.read_csv(R/'alignment_effects.csv')

a=pd.read_csv(R/'alignment_audit.csv')
old=pd.read_csv(R/'joint_speech_audit.csv')
assert len(m)==576 and len(e)==120 and len(a)==1758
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
    score=e[(e.dataset==ds)&(e.control=='matched')].pivot(index='method',columns='metric',values='score')
    np.testing.assert_allclose(score.joint,score.both+score.switch/2)
    for row in e[e.dataset==ds].itertuples():
        np.testing.assert_allclose(row.delta,score.loc[row.method,row.metric]-score.loc[row.control,row.metric],atol=1e-7)

repeat=[]
for i in range(0,576,72):
    name=f'decode_{i:04}.json'
    runs=[json.loads((root/'experiments'/k/name).read_text()) for k in ['joint_speech','offset_repeat','offset_sanity','offset_matched']]
    for group in zip(*runs):
        assert len(set(r['sid'] for r in group))==1 and len(set(tuple(r['hashes']) for r in group))==1
        for h,noise in enumerate(z['noise']):
            texts=[r['text'][h] for r in group]
            repeat.append(dict(batch=i,sid=group[0]['sid'],noise=noise,unique=len(set(texts)),
                archive_repeat=int(texts[0]==texts[1]),repeat_sanity=int(texts[1]==texts[2]),sanity_matched=int(texts[2]==texts[3]),repeat_matched=int(texts[1]==texts[3])))
df=pd.DataFrame(repeat)
assert len(df)==192
df.to_csv(R/'alignment_repeat.csv',index=False)
print('576 scores and 120 contrasts verified. Exact transcript matches',df.iloc[:,4:].sum().to_dict())
