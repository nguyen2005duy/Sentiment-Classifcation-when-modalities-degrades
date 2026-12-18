from edittrust_extract import R,np,coef,terms,pairs,groups
for src in ['beam','holdout','lock','sibling','severity','alignment_mosi']:
    z=np.load(R/f'veto_{src}.npz')
    assert groups.isdisjoint(z['source'])
    rows=[]
    for seq in pairs(src,z['ids']):
        vals=[]
        for a,b in seq:
            x=set(terms(a));y=set(terms(b))
            vals.append([sum(coef.get(t,0) for t in sorted(u)) for u in [x&y,x-y,y-x]])
        rows.append(vals)
    scores=np.array(rows).transpose(2,1,0)
    assert scores.shape==(3,z['p'].shape[-2],len(z['ids']))
    np.savez_compressed(R/f'sharedterm_{src}.npz',ids=z['ids'],scores=scores)
    print(src,scores.shape)
