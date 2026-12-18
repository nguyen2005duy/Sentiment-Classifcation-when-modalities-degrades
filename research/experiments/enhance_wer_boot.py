"""Resample foreground groups for word error, preserving all words within each sampled clip."""
from enhance_analysis import cases,np,pd,R,sources
df=pd.read_csv(R/'enhance_audit.csv')
rows=[]
for src in sources:
    for ds,y,g,*_ in cases(src):
        names,idx=np.unique(g,return_inverse=True)
        n=len(names);rng=np.random.default_rng(89216)
        w=rng.multinomial(n,np.full(n,1/n),12000)[:,idx]
        sub=df[(df.split==src)&(df.dataset==ds)]
        for cond,z in sub.groupby('condition'):
            assert len(z)==len(y)
            diff=(z.enhanced-z['shift']).to_numpy()
            denom=z.words.to_numpy()
            point=100*diff.sum()/denom.sum()
            b=100*(w@diff)/(w@denom)
            lo,l,h,hi=np.percentile(b,[.5,2.5,97.5,99.5])
            rows.append(dict(split=src,dataset=ds,condition=cond,delta=point,low=l,high=h,adjusted_low=lo,adjusted_high=hi))
out=pd.DataFrame(rows)
out.to_csv(R/'enhance_wer_boot.csv',index=False)
print(out.query("condition=='white'").round(3).to_string(index=False))
