from veto_analysis import R,pools,cases,np,pd
from sklearn.metrics import balanced_accuracy_score,f1_score,roc_auc_score
from scipy.special import expit,logit
df=pd.read_csv(R/'quota_metrics.csv')
boot=pd.read_csv(R/'quota_boot.csv')
keys=['split','dataset','condition','arch','seed','order']
base=df.query("method=='equal'").set_index(keys)
assert not df.duplicated(keys+['method']).any()
d=df.join(base[['uar','macro_f1','acc2','ece','auc']],on=keys,rsuffix='_base')
for m in ['uar','macro_f1','acc2','ece','auc']:d['d_'+m]=d[m]-d[m+'_base']
np.testing.assert_allclose(d.d_acc2,100*(d.fix-d.harm)/d.n,atol=1e-9)
assert (d.query("method not in ['beam','first_only']").requests==np.rint(d.query("method not in ['beam','first_only']").n/4)).all()
summary=d.groupby(['split','dataset','condition','method'])[['uar','macro_f1','acc2','ece','auc','gap','d_uar','d_macro_f1','d_acc2','d_ece','d_auc','fix','harm']].mean()
summary.to_csv(R/'quota_summary.csv')
for row in boot.itertuples():
    np.testing.assert_allclose(row.delta,summary.loc[(row.split,row.dataset,'speech',row.method),'d_uar'],atol=1e-9)
assert len(boot)==81
tab=df.set_index(keys+['method'])
count=0
for src in pools+['sibling']:
    for ds,y,group,p,raw,_,modes,_ in cases(src):
        for i,j,o,h in np.ndindex(p.shape[:-1]):
            a=p[i,j,o,h]
            ids=sorted(range(len(y)),key=lambda r:abs(a[r]-.5))[:round(len(y)/4)]
            mid=raw['equal'][i,j,0,h]
            b=a.copy();b[ids]=mid[ids]
            v=b.copy();v[sorted(ids,key=lambda r:-raw['veto'][i,j,0,h,r])]=sorted(b[ids],reverse=True)
            e=b.copy();e[ids]=expit((2*logit(mid)-logit(p[i,j,:,h]).mean(0))[ids])
            for method,x in [('veto',v),('bend',e)]:
                row=tab.loc[(src,ds,modes[h],['TMC','Softmax'][i],42+j,o,method)]
                label=x>.5
                prob=np.maximum(x,1-x)
                ece=sum(abs(((label==y)-prob)[(prob>l)&(prob<=r)].sum()) for l,r in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))/len(y)
                np.testing.assert_allclose([row.uar,row.macro_f1,row.auc,row.ece],100*np.array([balanced_accuracy_score(y,label),f1_score(y,label,average='macro'),roc_auc_score(y,x),ece]),atol=1e-8)
                count+=1
print(count,'metric rows verified and',len(boot),'bootstrap point estimates')
print(boot.query("method=='bend'").round(3).to_string(index=False))
print(summary.reset_index().query("condition=='speech'").pivot(index=['split','dataset'],columns='method',values='d_uar')[['logmean','probmean','bend','prob_bend','rank_bend','first_only']].round(3))
