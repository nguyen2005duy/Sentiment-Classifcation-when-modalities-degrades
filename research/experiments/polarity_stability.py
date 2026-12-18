from polarity_analysis import train,move,top,R,pd,np,expit,logit,slope
p=train['p'][:,:,[0,2]]
d=move(p,train['disagree'])
a=logit(train['p'][:,:,1])
y=train['label'].astype(int)
n=len(y)
assert n==len(set(train['source']))==284
k=round(n/4)
g=top(-abs(p-.5),k).mean(2)
def estimate(d,a,y,g):
    w=g/np.bincount(y)[y]
    def grad(x):return np.sum((expit(a+x*d)-y)*w*d)
    lo=-1;hi=1
    for _ in range(32):
        m=(lo+hi)/2
        if grad(m)>0:hi=m
        else:lo=m
    return (lo+hi)/2
assert abs(estimate(d,a,y,g)-slope)<1e-5
out=[]
for name,idx in [('all',slice(None)),('original',0),('white',1),('speech',2)]:
    D=d[:,:,idx];A=a[:,:,idx];G=g[:,:,idx]
    contrib=((expit(A)-y)*G*D/np.bincount(y)[y]).reshape(-1,n).sum(0)
    energy=(D**2*G*expit(A)*expit(-A)/np.bincount(y)[y]).reshape(-1,n).sum(0)
    for omit in [0,1,5,10]:
        mask=np.ones(n,bool)
        mask[np.argsort(-abs(contrib))[:omit]]=False
        rate=estimate(D[...,mask],A[...,mask],y[mask],G[...,mask])
        out.append(dict(condition=name,excluded=omit,slope=rate,nonzero=(abs(contrib)>1e-8).sum(),effective=energy.sum()**2/(energy@energy),top5_share=np.sort(abs(contrib))[-5:].sum()/abs(contrib).sum()))
x=pd.DataFrame(out)
x.to_csv(R/'polarity_stability.csv',index=False)
print(x.round(3).to_string(index=False))
