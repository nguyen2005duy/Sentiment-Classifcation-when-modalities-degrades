from selective_beam import data,cut,cases,pools,R,np,pd
d=pd.read_csv(R/'selective_beam_metrics.csv')
rows=[]
for src in pools+['sibling']:
    for ds,y,_,p,raw,_,modes,beam in cases(src):
        if beam is None:continue
        z=np.load(R/f'veto_{src}.npz')
        w=data[src][...,z['dataset']==ds]
        k=round(len(y)/4)
        part=d[(d.split==src)&(d.dataset==ds)&(d.method=='short_beam')].set_index(['arch','seed','order','condition'])
        for i,j,o,h in np.ndindex(p.shape[:-1]):
            ix=np.argsort(abs(p[i,j,o,h]-.5),kind='stable')[:k]
            x=p[i,j,o,h].copy()
            short=w[o,h,ix]<=cut
            x[ix]=raw['equal'][i,j,0,h,ix]
            x[ix[short]]=beam[i,j,h,ix[short]]
            row=part.loc[(['TMC','Softmax'][i],42+j,o,modes[h])]
            hit=(x>.5)==y
            np.testing.assert_allclose(row.uar,50*sum(hit[y==c].mean() for c in [0,1]))
            rows.append(dict(split=src,dataset=ds,condition=modes[h],arch=['TMC','Softmax'][i],seed=j+42,order=o,beam_share=short.mean(),beam_calls=short.sum(),shift_calls=k-short.sum()))
s=pd.DataFrame(rows)
s.to_csv(R/'selective_beam_calls.csv',index=False)
print(len(s),'rows verified')
print(s.query("condition=='speech'").groupby(['split','dataset']).beam_share.mean().round(3))
print(d.query("condition=='original'").pivot_table(index=['split','dataset'],columns='method',values='uar').round(3).to_string())
