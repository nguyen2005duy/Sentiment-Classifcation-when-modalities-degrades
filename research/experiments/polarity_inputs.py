from repair_analysis import R,np
from scipy.special import softmax
import sys
E=R.parents[1]/'experiments'
def collect(folder,ids):
    rows=[];keys=[]
    for path in sorted((E/folder).glob('text_*.npz')):
        with np.load(path) as f:
            x=f['x'].astype(float)
            assert x.shape[-1]==2181
            a=softmax(x[...,1024:1026],axis=-1)
            b=softmax(x[...,1794:1797],axis=-1)
            rows.extend(np.abs((a[...,1]-a[...,0])-(b[...,2]-b[...,0]))/2)
            keys.extend(f['ids'])
    np.testing.assert_array_equal(ids,keys)
    return np.stack(rows)
for src in sys.argv[1:]:
    z=np.load(R/('coupling_utility.npz' if src=='utility' else f'veto_{src}.npz'))
    ids=z['ids']
    if src=='beam':a=np.stack([collect(f,ids) for f in ('offset_matched','offset_speech')],-1)
    else:a=collect(src+'_speech',ids).reshape(len(ids),-1,2 if src=='utility' else 4)[:,:,:2]
    assert a.shape[1]==z['p'].shape[-2] and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    out=dict(ids=ids,disagree=a.transpose(2,1,0))
    if src=='utility':
        ref=np.load(R/'submission_benchmark.npz')
        assert set(ids)<=set(ref['calibration_ids']) and set(ids).isdisjoint(ref['fit_ids'])
        out.update(p=z['p'][:,:,:3],source=z['source'],label=z['label'])
    np.savez_compressed(R/f'polarity_{src}.npz',**out)
    print(src,a.shape,a.mean())
