import sys
from veto_analysis import np,pd,R,pools
from sklearn.metrics import balanced_accuracy_score,f1_score
def verify(prefix):
    d=pd.read_csv(R/f'{prefix}_metrics.csv')
    boot=pd.read_csv(R/f'{prefix}_boot.csv')
    match=pd.read_csv(R/f'{prefix}_match.csv')
    parts=pd.read_csv(R/f'{prefix}_components.csv')
    assert len(boot)==(136 if prefix=='veto' else 32) and (boot.resamples==12000).all()
    assert not d.duplicated(['split','dataset','order','condition','method','seed','arch']).any()
    assert d[['macro_f1','uar','acc2','ece']].apply(lambda col:col.between(0,100)).all().all()
    np.testing.assert_allclose(parts.fix,parts.toward_correct+parts.away_wrong,atol=1e-8)
    np.testing.assert_allclose(parts.harm,parts.toward_wrong+parts.away_correct,atol=1e-8)
    checked=0
    for src in (pools if prefix=='veto' else ['sibling']):
        z=np.load(R/f'veto_{src}.npz')
        if src=='sibling':
            assert len(set(z['source']))==len(z['ids'])==605
            for k in pools:assert set(z['ids']).isdisjoint(np.load(R/f'veto_{k}.npz')['ids'])
            np.testing.assert_allclose(z['p'][:,:,0,:,0],z['p'][:,:,2,:,0],atol=1e-8)
        modes={'sibling':['original','speech'],'alignment_mosi':['original','white'],'lock':['speech']}.get(src,['original','white','speech'])
        for ds in np.unique(z['dataset']):
            t=z['dataset']==ds;y=z['label'][t];n=len(y)
            raw=z['p'][...,t]
            tbl=d[(d.split==src)&(d.dataset==ds)].set_index(['arch','seed','order','condition','method'])
            assert len(tbl)==24*len(modes)*(13 if src=='alignment_mosi' else 14)
            random_net=[]
            for i,j,o,h in np.ndindex(2,6,2,len(modes)):
                x=raw[i,j,:,:,h]
                a=x[0,2*o]
                k=round(n/4)
                chosen=np.argsort(abs(a-.5),kind='stable')[:k]
                ordinary=x[0,1];candidate=x[1,1]
                safe=np.ptp((x[1]>.5).astype(int),axis=0)==0
                veto=np.where(safe,candidate,ordinary)
                if modes[h]=='speech':
                    flips=(ordinary[chosen]>.5)!=(candidate[chosen]>.5)
                    f=chosen[flips]
                    weights=1/(2*np.bincount(y)[y[f]])
                    random_net.append(100*safe[f].mean()*np.sum(weights*np.where((candidate[f]>.5)==y[f],1,-1)) if len(f) else 0.)
                for m,q in [('veto',veto),('equal',ordinary),('simple',candidate),('reference',x[2,1])]:
                    p=a.copy();p[chosen]=q[chosen]
                    label=p>.5;ok=label==y;c=np.maximum(p,1-p)
                    bins=np.digitize(c,np.linspace(0,1,11),right=True)
                    ece=sum(abs((ok-c)[bins==l].sum()) for l in np.unique(bins))/n
                    row=tbl.loc[(['TMC','Softmax'][i],j+42,o,modes[h],m)]
                    assert row.requests==k
                    np.testing.assert_allclose(row[['uar','acc2','macro_f1','ece']].to_numpy(float),100*np.array([balanced_accuracy_score(y,label),ok.mean(),f1_score(y,label,average='macro'),ece]),atol=1e-7)
                    checked+=1
            if random_net:
                r=match.query("split==@src and dataset==@ds and action=='simple'")
                np.testing.assert_allclose(np.mean(random_net),r.expected.iloc[0],atol=1e-8)
    for row in boot.itertuples():
        a=d[(d.split==row.split)&(d.dataset==row.dataset)&(d.condition==row.condition)].groupby('method').uar.mean()
        np.testing.assert_allclose(row.delta,a.veto-a[row.control],atol=1e-8)
    print(prefix,'all rows',len(d),'independent',checked,'bootstrap comparisons',len(boot))
if __name__=='__main__':verify('veto')
