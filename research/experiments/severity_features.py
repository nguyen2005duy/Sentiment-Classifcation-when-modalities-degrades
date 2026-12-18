import sys
from repair_analysis import R,np
E=R.parents[1]/'experiments'
fit=np.load(R/'agree_fit.npz')
for src in (sys.argv[1:] or ['sibling','beam','holdout','lock','severity']):
    z=np.load(R/f'veto_{src}.npz')
    assert set(z['source']).isdisjoint(fit['source'])
    path={'beam':'paired_training/test','lock':'babble_speech/projected'}.get(src,src+'_speech/projected')
    f=np.load(E/(path+'.npz'))
    np.testing.assert_array_equal(f['ids'],z['ids'])
    a=f['audio'][:,None] if src=='lock' else f['a']
    score=((a-fit['mean'])@fit['iso'][:,1]).T
    assert np.isfinite(score).all() and score.shape==z['beam'].shape[-2:]
    if src!='severity':
        c=np.load(R/f'veto_scalar_{src}.npz')
        np.testing.assert_array_equal(c['ids'],z['ids'])
        np.testing.assert_allclose(((score-fit['cuts'][1])/(1-fit['cuts'][1])).clip(0,1),c['coef'])
    np.savez_compressed(R/f'severity_score_{src}.npz',score=score,ids=z['ids'])
    print(src,score.shape)
