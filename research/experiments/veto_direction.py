from veto_analysis import cases,pools,top,R,np,pd,estimates
from sklearn.metrics import roc_auc_score
import sys
def run(prefix):
    rows=[];stats=[]
    for src in (pools if prefix=='veto' else ['sibling']):
        for ds,y,group,p,raw,enter,modes,beam in cases(src):
            gate=top(-abs(p-.5),round(len(y)/4))
            base=np.where(gate,raw['equal'],p)
            report=estimates(y,group)
            avg=lambda a:100*np.mean([a[...,y==c].mean(-1) for c in [0,1]],0)
            for h,cond in enumerate(modes):
                a=base[:,:,:,h];pred=a>.5;sel=gate[:,:,:,h]
                for method in ['veto','simple','reference']:
                    b=np.where(sel,raw[method][:,:,:,h],a);label=b>.5
                    matched=pred.copy();expected=(pred==y).astype(float)
                    for c in [False,True]:
                        eligible=sel&(pred==c)
                        flips=eligible&(label!=pred)
                        count=flips.sum(-1,keepdims=True)
                        flag=top(np.where(eligible,-abs(a-.5),-np.inf),count)
                        assert np.all(flag<=eligible)
                        matched^=flag
                        expected+=eligible*(1-2*((pred==y).astype(float)))*count/np.maximum(eligible.sum(-1,keepdims=True),1)
                    np.testing.assert_array_equal(label.sum(-1),matched.sum(-1))
                    for ctrl,z in [('margin',matched==y),('uniform',expected),('ordinary',pred==y)]:
                        d=(label==y).astype(float)-z
                        stats.append(dict(split=src,dataset=ds,method=method,condition=cond,control=ctrl,**report(d.mean(2))))
                    for ix in np.ndindex(a.shape[:-1]):
                        i,j,o=ix
                        def f1(l):
                            return 100*np.mean([2*((l==c)&(y==c)).sum()/((l==c).sum()+(y==c).sum()) for c in (0,1)])
                        def auc(scores,mask):
                            return 100*roc_auc_score(y[mask],scores[mask]) if len(np.unique(y[mask]))==2 else np.nan
                        m=matched[ix];l=label[ix];q=pred[ix];use=sel[ix]
                        rows.append(dict(split=src,dataset=ds,method=method,condition=cond,arch=['TMC','Softmax'][i],seed=j+42,order=o,
                            to_neg=(q&~l).sum(),to_pos=(~q&l).sum(),overlap=((l!=q)&(m!=q)).sum(),
                            neg_recall=100*(q[y==0].mean()-l[y==0].mean()),pos_recall=100*(l[y==1].mean()-q[y==1].mean()),
                            uar_vs_margin=avg((l==y).astype(float)-(m==y)),acc2_vs_margin=100*((l==y).mean()-(m==y).mean()),f1_vs_margin=f1(l)-f1(m),
                            auc_delta=auc(b[ix],slice(None))-auc(a[ix],slice(None)),requested_auc_delta=auc(b[ix],use)-auc(a[ix],use)))
            print(src,ds)
    d=pd.DataFrame(rows);e=pd.DataFrame(stats)
    d.to_csv(R/f'{prefix}_direction.csv',index=False)
    e.to_csv(R/f'{prefix}_direction_effects.csv',index=False)
    print(d.query("condition=='speech' and method=='veto'").groupby(['split','dataset']).agg({'to_neg':'sum','to_pos':'sum','overlap':'sum','neg_recall':'mean','pos_recall':'mean','uar_vs_margin':'mean','auc_delta':'mean','requested_auc_delta':'mean'}).round(3).to_string())
if __name__=='__main__':run('veto')
