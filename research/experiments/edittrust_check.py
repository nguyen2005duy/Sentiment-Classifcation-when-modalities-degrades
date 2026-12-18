from quota import R,np,pd,expit,logit,cases
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,f1_score
from collections import defaultdict
keys=['split','dataset','condition','arch','seed','order']
tables={}
for prefix in ['editqueue','edittrust']:
    df=pd.read_csv(R/f'{prefix}_metrics.csv',dtype={'condition':str})
    assert not df.duplicated(keys+['method']).any()
    s=df[~df.method.isin(['first_only','beam'])]
    assert (s.requests==np.rint(s.n/4)).all()
    tables[prefix]=df.set_index(keys+['method'])
    df.groupby(['split','dataset','condition','method'])[['uar','macro_f1','acc2','ece','gap','negative','positive','auc']].mean().to_csv(R/f'{prefix}_summary.csv')
a=tables['edittrust'].xs('equal',level='method').sort_index()
b=tables['editqueue'].xs('confidence',level='method').sort_index()
pd.testing.assert_frame_equal(a,b.astype({'requests':float}))
count=0
for src in ['beam','holdout','lock','severity','sibling','alignment_mosi']:
    z=np.load(R/f'veto_{src}.npz')
    shifts={}
    for prefix in tables:
        f=np.load(R/f'{prefix}_fit.npz')
        t=np.load(R/f'{prefix}_{src}.npz')
        assert not set(f['source'])&set(z['source'])
        np.testing.assert_array_equal(t['ids'],z['ids'])
        coef=f['coef']/f['scale']
        reliability=expit(t['x']@coef+(f['bias']-f['mean']@coef))
        r=np.zeros(int(t['H'])*len(t['ids'])*(2 if prefix=='editqueue' else 1))
        np.add.at(r,t['index'],t['w']*(reliability-(.5 if prefix=='edittrust' else 0)))
        shifts[prefix]=r.reshape(-1,int(t['H']),len(t['ids']))
    for ds,y,_,p,raw,_,modes,_ in cases(src):
        sel=z['dataset']==ds
        if src=='severity':modes=['0','10']
        k=round(len(y)/4)
        for i,j,o,h in np.ndindex(p.shape[:-1]):
            u=p[i,j,o,h];mid=raw['equal'][i,j,0,h]
            margin=np.log(u/(1-u))
            score=abs(margin)-np.where(u>.5,1,-1)*shifts['editqueue'][o,h,sel]/2
            odds=(mid/(1-mid))*np.exp(shifts['edittrust'][0,h,sel])
            for prefix,m,q,alt in [('editqueue','proposed',score,mid),('edittrust','trust',abs(u-.5),odds/(1+odds))]:
                x=u.copy();idx=sorted(range(len(y)),key=q.__getitem__)[:k];x[idx]=alt[idx]
                row=tables[prefix].loc[src,ds,modes[h],['TMC','Softmax'][i],42+j,o,m]
                label=x>.5
                c=np.maximum(x,1-x)
                ece=sum(abs(((label==y)-c)[(c>l)&(c<=r)].sum()) for l,r in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))/len(y)
                np.testing.assert_allclose([row.uar,row.macro_f1,row.acc2,row.ece,row.auc],100*np.array([balanced_accuracy_score(y,label),f1_score(y,label,average='macro'),(label==y).mean(),ece,roc_auc_score(y,x)]),atol=1e-8)
                count+=1
print('Verified',count,'primary rows and',len(a),'shared controls')
