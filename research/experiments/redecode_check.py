from pathlib import Path
from sklearn.metrics import balanced_accuracy_score,f1_score
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
m=pd.read_csv(R/'redecode_metrics.csv')
e=pd.read_csv(R/'redecode_effects.csv')
th=pd.read_csv(R/'redecode_thresholds.csv')[['ratio','confidence','movement']].values.reshape(2,6,3)
assert len(m)==960 and len(e)==108
for src in ['alignment','alignment_mosi']:
    z=np.load(R/f'redecode_{src}.npz')
    x=np.load(R/f'{src}.npz')['p'][:,:,:2,int(src=='alignment_mosi'):,:,1]
    p=z['p'];gate=z['gate']
    np.testing.assert_array_equal(x,p[:,:,:2])
    np.testing.assert_array_equal(p,np.where(gate,x[:,:,1:2],x[:,:,:1]))
    a=x[:,:,0];r=z['muted']
    q=np.stack([abs(a-r)/(abs(a-.5)+1e-6),-abs(a-.5),abs(a-r)],2)
    np.testing.assert_array_equal(gate[:,:,2:5],q>th[:,:,:,None,None])
    for ds in np.unique(z['dataset']):
        sel=z['dataset']==ds
        y=z['label'][sel]
        assert (gate[:,:,6:,...,sel].sum(-1)==round(len(y)/4)).all()
        sub=m[m.dataset==ds]
        table=sub.set_index(['arch','seed','method','condition'])
        for i,j,k,h in np.ndindex(p.shape[:4]):
            val=p[i,j,k,h,sel]
            out=val>.5
            ok=out==y
            conf=np.maximum(val,1-val)
            ece=sum(abs((ok-conf)[(conf>lo)&(conf<=hi)].sum()) for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))/len(y)
            row=table.loc[(z['arch'][i],42+j,z['method'][k],z['condition'][h])]
            np.testing.assert_allclose([row.uar,row.macro_f1,row.acc2,row.ece,row.requests],100*np.array([balanced_accuracy_score(y,out),f1_score(y,out,average='macro'),ok.mean(),ece,gate[i,j,k,h,sel].mean()]),atol=1e-6)
        for name,select in [('original',sub.condition=='original'),('joint',sub.condition!='original')]:
            scores=sub[select].groupby('method').uar.mean()
            for row in e[(e.dataset==ds)&(e.metric==name)].itertuples():
                np.testing.assert_allclose(row.delta,scores[row.method]-scores[row.control],atol=1e-7)
print('Verified 960 metric rows, 108 contrasts, threshold masks and exact batch counts')
