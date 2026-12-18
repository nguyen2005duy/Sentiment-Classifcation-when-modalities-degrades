from edittrust_extract import R,np,coef,df,pairs,train,groups
def first_features(a):
    out={}
    for size in (1,2):
        for i in range(len(a)-size+1):
            u=a[i:i+size];term=' '.join(u)
            if term not in coef:continue
            edge=min(i,len(a)-i-size)
            row=[size,np.log1p(df[term]),np.mean([np.log1p(df[t]) for t in u]),np.log1p(len(a)),np.log1p(edge)]
            if term not in out or row[-1]>out[term][-1]:out[term]=row
    return out
def save(src,z):
    ids=z['ids'];n=len(ids);H=z['p'].shape[-2]
    xs=[];ws=[];indices=[];miss=[]
    for i,seq in enumerate(pairs(src,ids)):
        assert len(seq)==H
        for h,pair in enumerate(seq):
            for o,a in enumerate(pair):
                d=first_features(a)
                for term,x in d.items():
                    xs.append(x);ws.append(coef[term]);indices.append((o*H+h)*n+i)
                if src=='utility':
                    other=first_features(pair[1-o])
                    miss.extend(int(t not in other) for t in d)
    np.savez_compressed(R/f'editqueue_{src}.npz',x=xs,w=ws,index=indices,miss=miss,ids=ids,source=z['source'],H=H)
    print(src,len(xs))
save('utility',train)
for src in ['beam','holdout','lock','sibling','severity','alignment_mosi']:
    z=np.load(R/f'veto_{src}.npz')
    assert not (groups|set(train['source']))&set(z['source'])
    save(src,z)
