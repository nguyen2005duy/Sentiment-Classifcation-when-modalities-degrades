from repair_analysis import np,pd,R,sources,top,estimates
methods=['utility','isotropic','crossing','gradient','confidence','random']
def scores(src):
    f=np.load(R/f'utility_scores_{src}.npz')
    z=np.load(R/f'{src}.npz')
    np.testing.assert_array_equal(f['ids'],z['ids'])
    np.testing.assert_array_equal(f['label'],z['label'])
    H=f['p'].shape[3]
    for ds in np.unique(f['dataset']):
        t=f['dataset']==ds
        yield ds,f['label'][t],f['source'][t],f['p'][...,t],f['mix'][...,t],{k:f[k][...,t] for k in methods},(z['p'][:,:,list(z['method']).index('beam_embed'),-H:,:,1][...,t] if 'beam_embed' in z['method'] else None)
def run():
    rows=[];effects=[]
    for src in sources:
        for ds,y,g,p,mix,S,beam in scores(src):
            n=len(y);k=round(n/4)
            avg=lambda x:100*np.mean([x[...,y==c].mean(-1) for c in [0,1]],0)
            base=(p>.5)==y
            report=estimates(y,g)
            gates={m:top(s,k) for m,s in S.items()}
            assert all(np.all(v.sum(-1)==k) for v in gates.values())
            gates.update(never=np.zeros_like(p,bool),always=np.ones_like(p,bool))
            predictions={m:np.where(gate,mix[:,:,None],p) for m,gate in gates.items()}
            if beam is not None:predictions['beam']=np.broadcast_to(beam[:,:,None],p.shape)
            values={}
            for m,a in predictions.items():
                hit=(a>.5)==y
                values[m]=hit.astype(float)
                uar=avg(hit);fix=avg(hit&~base);harm=avg(~hit&base)
                np.testing.assert_allclose(uar-avg(base),fix-harm,atol=1e-8)
                for i,j,o,h in np.ndindex(uar.shape):
                    ix=i,j,o,h
                    conf=np.maximum(a[ix],1-a[ix]);ok=hit[ix];pred=a[ix]>.5
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/n
                    f1=np.mean([2*(ok&(y==c)).sum()/((pred==c).sum()+(y==c).sum()) for c in [0,1]])
                    rows.append(dict(split=src,dataset=ds,method=m,arch=['TMC','Softmax'][i],seed=j+42,order=['first','shifted'][o],condition=['original','white','speech'][h],
                        uar=uar[ix],gap=uar[i,j,o,0]-uar[ix],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,fixed=fix[ix],broken=harm[ix],requests=int(gates[m][ix].sum()) if m!='beam' else np.nan))
            for c in values:
                if c=='utility':continue
                d=(values['utility']-values[c]).mean(2)
                for metric,x in [('joint',d[:,:,1:].mean(2)),('original',d[:,:,0])]:
                    effects.append(dict(split=src,dataset=ds,control=c,metric=metric,**report(x)))
    data=pd.DataFrame(rows)
    data.to_csv(R/'utility_metrics.csv',index=False)
    out=pd.DataFrame(effects)
    out.to_csv(R/'utility_conditional.csv',index=False)
    print(out.query("metric=='joint' and control in ['confidence','isotropic','never']").round(3).to_string(index=False))
if __name__=='__main__':run()
