from repair_analysis import R,np,pd
x=pd.read_csv(R/'severity_word_counts.csv',dtype={'condition':str})
table=[]
for ds,v in x.groupby('dataset'):
    assert not v.duplicated(['id','condition']).any()
    ids=v.id.unique();n=len(ids)
    W=np.random.default_rng(1248).multinomial(n,np.ones(n)/n,12000)
    W=np.vstack([np.ones(n),W])
    draws={}
    for mode in ['original','10','5','0']:
        q=v[v.condition==mode].set_index('id').loc[ids]
        keep=(q.words>0).astype(int).values
        refs=W@q.words.values
        vals={m:100*(W@(q[m].values*keep))/refs for m in ['greedy','shift','top','runner']}
        vals['greedy_pair_mean']=(vals['greedy']+vals['shift'])/2
        vals['top_minus_greedy_pair']=vals['top']-vals['greedy_pair_mean']
        for m in ['align_change','beam_change']:vals[m]=100*(W@q[m].values)/n
        draws[mode]=vals
    draws['0_minus_10']={k:draws['0'][k]-draws['10'][k] for k in vals}
    for mode,values in draws.items():
        for m,a in values.items():
            l,r=np.percentile(a[1:],[2.5,97.5])
            table.append(dict(dataset=ds,condition=mode,metric=m,value=a[0],low=l,high=r,empty_references=n-keep.sum()))
out=pd.DataFrame(table)
out.to_csv(R/'severity_wer.csv',index=False)
print(out.pivot(index=['dataset','condition'],columns='metric',values='value').round(2).to_string())
print('empty reference count per dataset',out.groupby('dataset').empty_references.first().to_dict())
