from repair_analysis import R,pd,np
from veto_analysis import cases
from sklearn.metrics import balanced_accuracy_score,f1_score,roc_auc_score
df=pd.read_csv(R/'sharedterm_metrics.csv',dtype={'condition':str})
keys=['split','dataset','condition','arch','seed','order']
assert not df.duplicated(keys+['method']).any()
tab=df[df.method=='shared'].set_index(keys)
count=0
for src in df.split.unique():
    z=np.load(R/f'veto_{src}.npz')
    t=np.load(R/f'sharedterm_{src}.npz')
    for ds,y,_,p,raw,_,modes,_ in cases(src):
        if src=='severity':modes=['0','10']
        common=t['scores'][0][:,z['dataset']==ds]
        for i,j,o,h in np.ndindex(p.shape[:-1]):
            x=p[i,j,o,h].copy()
            for k in sorted(range(len(x)),key=lambda l:abs(x[l]-.5))[:round(len(x)/4)]:
                new=raw['equal'][i,j,0,h,k]
                if (new>.5)==(x[k]>.5) or common[h,k]==0 or (common[h,k]>0)!=(x[k]>.5):x[k]=new
            row=tab.loc[src,ds,modes[h],['TMC','Softmax'][i],42+j,o]
            c=np.maximum(x,1-x)
            ok=(x>.5)==y
            ece=sum(abs((ok-c)[(c>l)&(c<=r)].sum()) for l,r in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))/len(y)
            np.testing.assert_allclose([row.uar,row.macro_f1,row.acc2,row.ece,row.auc],100*np.array([balanced_accuracy_score(y,x>.5),f1_score(y,x>.5,average='macro'),ok.mean(),ece,roc_auc_score(y,x)]),atol=1e-8)
            count+=1
assert count==len(tab)
print(count,'shared rows independently verified')
df.groupby(['split','dataset','condition','method'])[['uar','macro_f1','acc2','ece','gap','negative','positive','auc']].mean().to_csv(R/'sharedterm_summary.csv')
