import torch
def penalty(mode,clean,noisy,y):
    def gap(x):
        a,b=x[y==1],x[y==0]
        return a[:,None]-b[None,:]
    if y.min()==y.max():return noisy.sum()*0
    d=gap(clean.detach())
    if mode=='permuted': d=d.roll((1,1),(0,1))
    mask=d>0
    target=d.clamp(0,1)
    if mode=='unit':mask=torch.ones_like(mask);target=torch.ones_like(d)
    elif mode=='zero':target=torch.zeros_like(d)
    elif mode not in ['capped','permuted']:raise ValueError(mode)
    z=(target-gap(noisy)).relu()
    return .1*(mask*torch.where(z<1,z.square()/2,z-.5)).mean()
def ranking(mode,clean,noisy,y):
    def odds(x):
        z=x.clamp_min(1e-7).log()
        return z[:,1]-z[:,0]
    return penalty(mode,odds(clean),odds(noisy),y)
if __name__=='__main__':
    y=torch.tensor([1,0,0,1])
    clean=torch.tensor([3.,-1.,2.,1.],requires_grad=True)
    noisy=torch.tensor([0.,1.,1.,-1.],requires_grad=True)
    for m in ['unit','capped','zero','permuted']:
        a=penalty(m,clean,noisy,y)
        torch.testing.assert_close(a,penalty(m,clean-3,noisy+7,y))
        a.backward()
        assert clean.grad is None and abs(noisy.grad.sum())<1e-6
        noisy.grad.zero_()
        assert penalty(m,clean,noisy,y*0).item()==0
    assert penalty('capped',clean,clean,y).item()==0
    print('Verified clean detachment, shift invariance, zero gradient sum and single-class fallback')
