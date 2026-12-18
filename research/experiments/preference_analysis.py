from repair_analysis import run,R,np,pd
ordering=[]
def errors(src,z,H):
    def read(name):
        f=pd.read_csv(R/f'{name}_audit.csv')
        np.testing.assert_array_equal(f.iloc[:,0],np.repeat(z['ids'],H))
        np.testing.assert_array_equal(f['condition' if H==2 else 'noise'],np.tile(['original','white','speech'][:H],len(z['ids'])))
        return f
    if src=='beam':
        a=read('alignment');b=read('offset')
        np.testing.assert_array_equal(a.sha,b.sha)
        e=a.shift_errors-b.shift_errors
    elif src=='holdout':
        a=read(src);e=a.greedy-a['shift']
    else:
        a=read(src);e=a.errors-a.shifted_errors
    return e.to_numpy().reshape(-1,H).T
def transform(src,z,take,base,q,g,y):
    H=q.shape[2];vals=[]
    for arch in z['arch']:
        for s in z['seed']:
            with np.load(R/f'preference_{src}_{arch}_{s}.npz') as f:
                np.testing.assert_array_equal(f['ids'],z['ids'])
                vals.append(f['p'][...,take])
                w=f['w'].T[:,take]
    p=np.stack(vals).reshape(2,6,5,H,-1)
    np.testing.assert_allclose(p[:,:,0],q,atol=2e-6)
    e=errors(src,z,H)[:,take]
    ds=z['dataset'][take][0] if H==3 else 'CMU-MOSI'
    for h in range(H):
        mask=e[h]!=0
        win=((w[h]-.5)*e[h]>0)+.5*(w[h]==.5)
        ordering.append(dict(split=src,dataset=ds,condition=['original','white','speech'][h],unequal=mask.sum(),pairs=len(y),wins=win[mask].sum(),accuracy=win[mask].mean(),requested_accuracy=np.average(win[mask],weights=g[:,:,h].sum((0,1))[mask])))
    raw=z['p'][:,:,:,-H:,:,1][...,take]
    shift=raw[:,:,2]
    candidates=dict(equal=q,pair=p[:,:,1],reverse=p[:,:,2],absolute=p[:,:,3],norm=p[:,:,4],shift=shift,probability=raw[:,:,3],
        word_oracle=np.where(e>0,shift,np.where(e<0,base,q)),label_oracle=np.where((base>.5)==y,base,shift))
    if 'beam_embed' in z['method']:candidates['beam_after_first']=raw[:,:,list(z['method']).index('beam_embed')]
    preds={k:np.where(g,v,base) for k,v in candidates.items()}
    return dict(**preds,never=base),{k:g for k in preds}
if __name__=='__main__':
    run('preference',primary='pair',transform=transform)
    pd.DataFrame(ordering).to_csv(R/'preference_ordering.csv',index=False)
