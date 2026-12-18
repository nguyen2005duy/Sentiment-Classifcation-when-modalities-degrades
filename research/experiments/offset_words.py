from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]/'results'
rows=[]
for name in ['alignment','alignment_mosi']:
    z=np.load(R/f'{name}.npz')
    mosi=name.endswith('mosi')
    if mosi:
        a=pd.read_csv(R/'alignment_mosi_audit.csv')
        a=a[a.condition=='white']
        np.testing.assert_array_equal(a.sid,z['ids'])
        orig,shift=[a[k].to_numpy()[None,:] for k in ['errors','shifted_errors']]
        words=a.words.to_numpy()[None,:]
    else:
        a,b=[pd.read_csv(R/f'{k}_audit.csv') for k in ['alignment','offset']]
        np.testing.assert_array_equal(a.sha,b.sha)
        np.testing.assert_array_equal(a.words,b.words)
        np.testing.assert_array_equal(a.sample_id,np.repeat(z['ids'],3))
        orig,shift,words=[k.to_numpy().reshape(-1,3)[:,1:].T for k in [a.shift_errors,b.shift_errors,a.words]]
    y=z['label']
    p=z['p'].argmax(-1)
    delta=((p[:,:,1]==y).astype(float)-(p[:,:,0]==y)).mean((0,1))[2 if mosi else 1:]
    ds=np.full(len(y),'CMU-MOSI') if mosi else z['dataset']
    frame=pd.read_csv(R/f'{name}_effects.csv')
    for d in np.unique(ds):
        sel=ds==d
        score=lambda x:100*np.mean([x[:,sel&(y==c)].mean() for c in [0,1]])
        total=0
        for k,h in [('fewer',shift<orig),('equal',shift==orig),('more',shift>orig)]:
            net=score(h*delta);total+=net
            rows.append(dict(dataset=d,word_errors=k,waveforms=h[:,sel].sum(),balanced_mass=score(h),contribution=net))
        tab=frame[frame.excluded==-1] if mosi else frame[frame.dataset==d]
        ref=tab[(tab.method=='blend')&(tab.control=='matched')&(tab.metric=='joint')].iloc[0]
        np.testing.assert_allclose(total,ref.delta,atol=1e-6)
        print(d,'original and shifted WER',*[round(100*x[:,sel].sum()/words[:,sel].sum(),2) for x in [orig,shift]])
df=pd.DataFrame(rows)
df.to_csv(R/'alignment_words.csv',index=False)
print(df.round(3).to_string(index=False))
