"""Six-seed factorial decomposition of three paired filters."""
from pathlib import Path
import numpy as np,csv
R=Path(__file__).resolve().parents[1]/'results'
ref=np.load(R/'submission_benchmark.npz')
methods=['base','t','a','v','ta','tv','av','tav','diagonal','rotated']
views={'clean':[0],'singles':[1,2,3],'pairs':[4,5,6],'triple':[7],'masks':[8,9],'noise':[10,14,15]}
archs=['TMC','Softmax']
metrics=[];effects=[];scores={}
for arch in archs:
    for s in range(42,48):
        for m in methods:
            src,k=('directional','base') if m=='base' else ('noise','plain') if m=='tav' and s<45 else ('channel',m)
            with np.load(R/f'{src}_runs'/f'{arch}_{s}_{k}.npz') as f:
                np.testing.assert_array_equal(f['sample_id'],ref['sample_id'])
                assert str(f['method'])==k and int(f['seed'])==s and str(f['arch'])==arch
                if m!='base':assert float(f['max_error'])<3e-5
                p=f['probabilities']
                np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
                assert p.min()>=0 and np.isfinite(p).all()
                cells=f['condition']
            for ds in np.unique(ref['dataset']):
                take=ref['dataset']==ds
                y=ref['label'][take]
                q=p[:,take]
                pred=q.argmax(-1);hits=pred==y
                rec=np.array([hits[:,y==i].mean(1) for i in [0,1]])
                uar=rec.mean(0)
                mf=np.mean([2*(hits&(y==i)).sum(1)/((y==i).sum()+(pred==i).sum(1)) for i in [0,1]],axis=0)
                for j,c in enumerate(cells):
                    conf=q[j].max(-1).astype(float)
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=hits[j]-conf)).sum()/len(y)
                    metrics.append(dict(dataset=ds,arch=arch,seed=s,method=m,condition=c,uar=uar[j]*100,macro_f1=mf[j]*100,
                                        acc2=hits[j].mean()*100,ece=ece*100,gap=(uar[0]-uar[j])*100,neg=rec[0,j]*100,pos=rec[1,j]*100))
                for v,ix in views.items():
                    scores.setdefault((ds,m,v),[]).append(hits[ix].mean(0))
def write(k,rows):
    with (R/f'channel_{k}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
write('metrics',metrics)
lines=['# Which channels benefit from attenuation?','','Six seeds and two architectures. A positive effect means higher UAR in percentage points. Each marginal effect averages the four matched comparisons with the other two filters held fixed. Intervals resample source groups 4,000 times with fixed trained models. Seeds 42–44 overlap with the preliminary study. Other seeds use the same test data. See the [protocol](../experiments/channel_protocol.md).','']
for ds in np.unique(ref['dataset']):
    take=ref['dataset']==ds
    y=ref['label'][take]
    groups,g=np.unique(ref['source_group'][take],return_inverse=True)
    n=len(groups)
    w=np.random.default_rng(42).multinomial(n,np.ones(n)/n,4000).astype(float)
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    for arch,sl in [('mean',slice(None)),('TMC',slice(6)),('Softmax',slice(6,None))]:
        table={}
        for v in views:
            z={m:np.stack(scores[ds,m,v])[sl] for m in methods}
            diff={m:z[m]-z['base'] for m in methods[1:]}
            for ch in 'tav':
                pairs=[(m,''.join(x for x in m if x!=ch) or 'base') for m in methods[1:8] if ch in m]
                assert len(pairs)==4
                diff['marginal '+ch]=np.mean([z[a]-z[b] for a,b in pairs],0)
            for k in ['rotated','diagonal']:diff['tav minus '+k]=z['tav']-z[k]
            for k,delta in diff.items():
                seeds=100*np.mean([delta[:,y==c].mean(1) for c in [0,1]],axis=0).reshape(-1,6).mean(0)
                avg=delta.mean(0)
                draws=100*np.mean([(w@np.bincount(g[y==c],weights=avg[y==c],minlength=n))/den[c] for c in [0,1]],0)
                lo,hi=np.percentile(draws,[2.5,97.5])
                table[k,v]=f'{seeds.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]'
                effects.append(dict(dataset=ds,arch=arch,contrast=k,view=v,delta=seeds.mean(),low=lo,high=hi,
                                    **{f'seed{i}':a for i,a in enumerate(seeds,42)}))
        lines+=[f'## {ds} · {arch}','','| Filter vs baseline or contrast | Clean | Triple | Noisy ASR |','|---|---:|---:|---:|']
        for k in diff:lines.append('| '+k+' | '+' | '.join(table[k,v] for v in ['clean','triple','noise'])+' |')
        lines+=['']
write('effects',effects)
(R/'channel.md').write_text('\n'.join(lines))
