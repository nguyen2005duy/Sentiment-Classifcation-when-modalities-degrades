"""Portable training replay from frozen feature rows, without media or neural weights."""
from utility_fit import R,np,fit,predict,sources
from pathlib import Path
import hashlib
f=np.load(R/'utility_fit.npz')
y=f['label'];p=f['p']
outcome=(((f['mix']>.5)==y).astype(int)[:,:,None]-((p>.5)==y))
weights=len(y)/(2*np.bincount(y)[y])
w=np.broadcast_to(weights,p.shape).flatten()/np.prod(p.shape[:-1])
for name,key,k in [('utility','projected','projected'),('isotropic','isotropic','isotropic_features')]:
    model=fit(f[key].reshape(-1,3),outcome.flatten(),w)
    for src in sources:
        z=np.load(R/f'utility_scores_{src}.npz')
        scores=predict(model,z[k])
        np.testing.assert_allclose(scores,z[name],atol=1e-8)
        assert set(z['source']).isdisjoint(f['source'])
        print('replayed',src,name,scores.shape)
