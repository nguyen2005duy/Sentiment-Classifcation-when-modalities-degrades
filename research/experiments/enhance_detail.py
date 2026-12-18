"""Post hoc accounting for which requests produce the gain over plain realignment."""
from enhance_analysis import R,cases,top,np,pd,sources
a=pd.read_csv(R/'enhance_audit.csv')
rows=[]
for src in sources:
    for ds,y,group,p,q,e,r,flat,s,beam in cases(src):
        t=a[(a.split==src)&(a.dataset==ds)]
        g=top(-abs(p-.5),round(len(y)/4))
        active=g&(flat>=.3)
        words=t.words.to_numpy().reshape(len(y),-1).T
        before=t['shift'].to_numpy().reshape(len(y),-1).T
        after=t.enhanced.to_numpy().reshape(len(y),-1).T
        delta=(((e>.5)==y).astype(float)-((q>.5)==y))*active
        def avg(x):return 100*np.mean([x[...,y==c].mean(-1) for c in [0,1]],0)
        for h in range(len(flat)):
            u=active[:,:,h]
            change=delta[:,:,h]
            def wer(x):return 100*(x[h]*u).sum()/(words[h]*u).sum() if (words[h]*u).sum() else np.nan
            gains={k:avg(change*mask[h]).mean() for k,mask in [('fewer',after<before),('tied',after==before),('more',after>before)]}
            np.testing.assert_allclose(sum(gains.values()),avg(change).mean(),atol=1e-9)
            rows.append(dict(split=src,dataset=ds,condition=['original','white','speech'][h],eligible=int(g[:,:,h].sum()),enhanced=int(u.sum()),unique_enhanced=u.any((0,1)).sum(),
                plain_wer=wer(before),enhanced_wer=wer(after),delta=avg(change).mean(),fixed=avg(change>0).mean(),broken=avg(change<0).mean(),
                clips_changed=(change!=0).any((0,1)).sum(),**gains))
out=pd.DataFrame(rows)
out.to_csv(R/'enhance_detail.csv',index=False)
print(out.round(3).to_string(index=False))
print('milliseconds',a[['ms','decode_ms']].median())
