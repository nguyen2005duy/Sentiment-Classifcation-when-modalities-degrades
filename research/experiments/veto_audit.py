from veto_analysis import R,pd,np,pools
scores=pd.read_csv(R/'veto_scalar_metrics.csv')
seen=set()
for prefix in ['veto','sibling']:
    table=pd.read_csv(R/f'{prefix}_metrics.csv')
    comparison=pd.read_csv(R/f'{prefix}_direction.csv')
    d=pd.read_csv(R/f'{prefix}_direction_effects.csv')
    for k in ['veto','equal']:
        keys=['split','dataset','condition','arch','seed','order']
        s=scores[scores.method==k].set_index(keys)
        m=table[table.method==k].set_index(keys)
        for metric in ['uar','macro_f1','acc2','ece']:
            np.testing.assert_allclose(m[metric],s.loc[m.index,metric],atol=1e-7)
    for key,g in comparison.groupby(['split','dataset','condition','method']):
        src,ds,h,m=key
        t=table[(table.split==src)&(table.dataset==ds)&(table.condition==h)].groupby('method').uar.mean()
        np.testing.assert_allclose((g.pos_recall+g.neg_recall).mean()/2,t[m]-t.equal,atol=1e-8)
        v=d.query("split==@src and dataset==@ds and condition==@h and method==@m and control=='margin'")
        np.testing.assert_allclose(g.uar_vs_margin.mean(),v.delta.item(),atol=1e-8)
    for src in (pools if prefix=='veto' else ['sibling']):
        z=np.load(R/f'veto_{src}.npz')
        if prefix=='veto':seen.update(z['source'])
        else:
            for ds in np.unique(z['dataset']):
                t=z['dataset']==ds
                print(ds,'old sources',len(set(z['source'][t])&seen),'of',t.sum(),'class counts',np.bincount(z['label'][t]))
    print('audited',prefix,len(comparison),'direction rows')
