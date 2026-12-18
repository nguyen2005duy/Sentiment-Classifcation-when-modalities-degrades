from severity_analysis import R,np,pd,batches,top
from repair_analysis import estimates
w=pd.read_csv(R/'severity_word_counts.csv',dtype={'condition':str})
z=np.load(R/'veto_sibling.npz')
rows=[]
for ds,modes,y,groups,p,mid,beam,score in batches('sibling'):
    ids=z['ids'][z['dataset']==ds]
    report=estimates(y,groups)
    for h,mode in enumerate(modes):
        v=w[w.condition==mode].set_index('id').loc[ids]
        change=(v.top+v.runner-v.greedy-v['shift']).values
        gate=top(-abs(p[:,:,:,h]-.5),round(len(ids)/4))
        good=(beam[:,:,:,h]>.5)==y
        prev=(mid[:,:,:,h]>.5)==y
        d=(good.astype(float)-prev)*gate
        total=0
        for name,flag in [('fewer',change<0),('equal',change==0),('more',change>0)]:
            value=report((d*flag).mean(2))
            total+=value['delta']
            rows.append(dict(dataset=ds,condition=mode,beam_errors=name,request_share=(gate*flag).sum()/gate.sum(),changed=((d!=0)*flag).sum(),unique_changed=((d!=0)*flag).any((0,1,2)).sum(),**value))
        np.testing.assert_allclose(total,report(d.mean(2))['delta'],atol=1e-9)
out=pd.DataFrame(rows)
out.to_csv(R/'severity_links.csv',index=False)
print(out.pivot(index=['dataset','condition'],columns='beam_errors',values='delta').round(3).to_string())
