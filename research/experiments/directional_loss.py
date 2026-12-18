"""True-label probability margins for paired training. The clean anchor is detached."""
import torch
METHODS=('base','directional','symmetric','ungated','gated','boundary')

EXTENSION=('balanced','brier')

def margin_loss(method, clean, degraded, target, weights=None):
    if method in EXTENSION:
        if weights is None:
            raise ValueError("Training frequencies required")
        q=degraded.gather(1,target[:,None]).flatten()
        if method=='balanced':
            p=clean.detach().gather(1,target[:,None]).flatten()
            penalty=(p>.5)*(p-q).relu().square()
        else:
            penalty=(1-q).square()
        return (weights[target]*penalty).mean()
    if method not in METHODS[1:]:
        raise ValueError(method)
    a,b=(2*p.gather(1,target[:,None]).flatten()-1 for p in (clean.detach(),degraded))
    diff=(a.clamp_max(.2) if method=='boundary' else a)-b
    if method in ('directional','ungated','boundary'):
        diff=diff.relu()
    if method in ('directional','gated','boundary'):
        diff=diff*(a>0)
    return .25*diff.square().mean()
