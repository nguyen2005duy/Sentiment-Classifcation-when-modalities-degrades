"""Test the isolated transcript-versus-acoustic loss contrast on the third corpus."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'mosi_transfer.npz')
y=z['label']
groups,g=np.unique(z['source'],return_inverse=True)
n=len(groups)
pred=z['probabilities'].argmax(-1)
hits=pred==y
conds=list(z['condition'])
methods=list(z['method'])
def value(m,c):
    return hits[:,:,methods.index(m),conds.index(c)].mean(0)
def base(c):return value('base',c)
rows=[]
comparisons={'audio loss':base('mask')-base('audio'),'transcript loss':base('mask')-base('text'),
             'extra transcript loss':base('audio')-base('text'),'joint loss':base('mask')-base('joint'),
             'excess loss':base('audio')+base('text')-base('mask')-base('joint')}
for name in ['clean','joint']:
    for ch in 'tav':
        pairs=[(m,''.join(h for h in m if h!=ch) or 'base') for m in methods[1:8] if ch in m]
        comparisons[name+' marginal '+ch]=np.mean([value(m,name)-value(c,name) for m,c in pairs],0)
    for m in methods[1:]:
        comparisons[name+' '+m+' minus base']=value(m,name)-base(name)
rng=np.random.default_rng(886)
w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
u=rng.multinomial(6,np.ones(6)/6,8000)/6
for contrast,delta in comparisons.items():
    pred_by_class=[];draws=[]
    for c in range(2):
        ix=y==c
        den=w@np.bincount(g[ix],minlength=n)
        h=np.stack([np.bincount(g[ix],weights=100*v[ix],minlength=n) for v in delta])
        pred_by_class.append(100*delta[:,ix].mean(1))
        draws.append(((w@h.T)*u).sum(1)/np.maximum(den,1))
        assert den.min()>0
    for i,metric in enumerate(['negative recall','positive recall','UAR']):
        samples=np.mean(draws,0) if i==2 else draws[i]
        est=np.mean(pred_by_class,0) if i==2 else pred_by_class[i]
        lo,hi=np.percentile(samples,[2.5,97.5])
        rows.append(dict(contrast=contrast,metric=metric,delta=est.mean(),low=lo,high=hi,positive_seeds=int((est>0).sum())))
df=pd.DataFrame(rows)
df.to_csv(R/'mosi_paths.csv',index=False)
sub=df[df.metric=='UAR'].set_index('contrast')
print(sub.iloc[:9].round(3))
path=R/'mosi_transfer.md'
prior=path.read_text().split('## Isolating the speech paths')[0].rstrip()
lines=[prior,'','## Isolating the speech paths','',
       'This secondary analysis was specified after examining MOSEI and MELD, before scoring MOSI. With the surgical mask held fixed, each loss uses unperturbed speech and its Whisper transcript as reference. Extra transcript loss equals transcript loss minus acoustic loss. Excess loss is joint loss minus both isolated losses. Marginal filter effects are signed UAR changes averaged over the four other-channel settings. Intervals resample 31 source videos and six training seeds independently using the same draws for paired models.','',
       '| Contrast | UAR points | 95% interval | Positive seeds |','|---|---:|---:|---:|']
for k,r in sub.iterrows():
    if 'minus base' in k:continue
    lines.append(f'| {k} | {r.delta:+.2f} | [{r.low:+.2f}, {r.high:+.2f}] | {int(r.positive_seeds)}/6 |')
lines+=['','[Class-level effects and intervals](mosi_paths.csv) · [Per-run metrics](mosi_metrics.csv) · [Paired source intervals](mosi_effects.csv)']
path.write_text('\n'.join(lines)+'\n')
