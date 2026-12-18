from repair_analysis import R,sources,estimates,top,np,pd
effects=pd.read_csv(R/'order_effects.csv')
rows=[]
for src in sources:
    z=np.load(R/f'{src}.npz')
    H=2 if src=='alignment_mosi' else 3
    sets=z['dataset'] if H==3 else np.full(len(z['ids']),'CMU-MOSI')
    raw=z['p'][:,:,:3,-H:,:,1].astype(float)
    for ds in np.unique(sets):
        t=sets==ds;y=z['label'][t]
        k=round(len(y)/4);r=k/len(y)
        report=estimates(y,z['source'][t])
        a,m,b=[raw[:,:,i][...,t] for i in range(3)]
        A,M,B=[((x>.5)==y).astype(float) for x in [a,m,b]]
        ga,gb=[top(-abs(x-.5),k).astype(float) for x in [a,b]]
        mix=((ga+gb)/2-r)*(M-(A+B)/2)
        side=(ga-gb)*(B-A)/4
        total=((ga-r)*(M-A)+(gb-r)*(M-B))/2
        np.testing.assert_allclose(total,mix+side,atol=1e-12)
        np.testing.assert_allclose(side,(ga*(B-A)+gb*(A-B))/4)
        for name,d in [('mix',mix),('side',side),('total',total),('mix_vs_coin',mix+r*(M-(A+B)/2))]:
            noisy=d[:,:,1:].mean(2)
            for metric,v in [('joint',noisy),('original',d[:,:,0]),('excess',noisy-d[:,:,0])]:
                info=report(v)
                if name=='total' and metric!='excess':
                    old=effects.query("split==@src and dataset==@ds and order=='average' and metric==@metric and contrast=='confidence_random'")
                    np.testing.assert_allclose([info[q] for q in info],old[list(info)].values[0],atol=1e-9)
                rows.append(dict(split=src,dataset=ds,component=name,metric=metric,**info))
df=pd.DataFrame(rows)
df.to_csv(R/'mechanism_components.csv',index=False)
print(df.pivot(index=['split','dataset'],columns=['component','metric'],values='delta').round(3).to_string())
