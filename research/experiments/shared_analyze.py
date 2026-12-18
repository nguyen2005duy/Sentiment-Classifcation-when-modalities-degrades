"""Source-paired effects. Aggregate draw scores, never pool predictions as independent clips."""
from pathlib import Path
import numpy as np
import csv,sys
R=Path(__file__).resolve().parents[1]/'results'
methods=['base','balanced','brier','original','crossed','matched']
prefix='shared'
if '--filters' in sys.argv:
    prefix='filter_probe'
    methods=['base','plain','protected','permuted','mean','mid','both','shuffled']
if '--channel' in sys.argv:
    prefix='channel_probe'
    methods=['base','t','a','v','ta','tv','av','tav','diagonal','rotated']
if '--rank' in sys.argv:
    prefix='rank_probe'
    methods=['base','capped','unit','zero','permuted']
if '--anchor' in sys.argv:
    prefix='anchor_probe'
    methods=['base','anchor','full','midpoint','pc','average','unpaired','mean','tav','diagonal']
ns=3 if prefix=='filter_probe' else 6
archs=['TMC','Softmax']
ref=np.load(R/'submission_benchmark.npz')
z=np.load(R.parent.parent/'experiments/shared_speech/projected.npz')
records=[];effects=[];clips=[]
def write(name,rows):
    with (R/f'{prefix}_{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def metrics(p,y):
    pred=p.argmax(-1)
    right=pred==y
    conf=p.max(-1)
    ece=sum(abs(((right-conf)*((conf>lo)&(conf<=hi))).mean()) for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))
    rec=[right[y==i].mean() for i in range(2)]
    f1=np.mean([2*(right&(y==i)).sum()/((pred==i).sum()+(y==i).sum()) for i in range(2)])
    return np.array([np.mean(rec),f1,right.mean(),ece,*rec])*100
keys=['uar','macro_f1','acc2','ece','recall0','recall1']
parts={'original':[(0,0)],'audio':[(1,0),(2,0)],'text':[(0,1),(0,2)],'same':[(1,1),(2,2)],'cross':[(1,2),(2,1)]}
P={}
for arch in archs:
    for s in range(42,42+ns):
        for m in methods:
            with np.load(R/('shared_runs' if m=='base' else prefix+'_runs')/f'{arch}_{s}_{m}.npz') as f:
                np.testing.assert_array_equal(f['ids'],z['ids'][:256])
                np.testing.assert_array_equal(f['test'],ref['sample_id'])
                assert str(f['arch'])==arch and str(f['method'])==m and int(f['seed'])==s
                p,a=f['p'],f['archive']
                for q in [p,a]:
                    assert np.isfinite(q).all() and q.min()>=0
                    np.testing.assert_allclose(q.sum(-1),1,atol=1e-6)
                P[arch,s,m]=p,a
for d in ['CMU-MOSEI','MELD']:
    for scope in ['probe','archive']:
        probe=scope=='probe'
        mask=(z['dataset'][:256] if probe else ref['dataset'])==d
        ids=(z['ids'][:256] if probe else ref['sample_id'])[mask]
        y=(z['label'][:256] if probe else ref['label'])[mask]
        groups=(z['source'][:256] if probe else ref['source_group'])[mask]
        gi,g=np.unique(groups,return_inverse=True)
        n=len(gi)
        w=np.random.default_rng(492).multinomial(n,np.ones(n)/n,4000).astype(float)
        den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
        assert all((k>0).all() for k in den)
        data={}
        for (arch,s,m),(p,a) in P.items():
            conditions={v+'_'+k:np.stack([p[i,j,h][mask] for j,h in pairs]) for i,v in enumerate(['clear','mask']) for k,pairs in parts.items()} if probe else {'clean':a[0][mask][None],'triple':a[1][mask][None]}
            for k,q in conditions.items():
                scores=np.mean([metrics(r,y) for r in q],axis=0)
                if k in ['clear_original','clean']:base=scores[0]
                records.append(dict(dataset=d,scope=scope,arch=arch,seed=s,method=m,condition=k,clips=len(y),sources=n,
                                    **dict(zip(keys,scores)),gap=base-scores[0]))
                correct=(q.argmax(-1)==y).mean(0)
                prob=q[:,np.arange(len(y)),y].astype(float).mean(0)
                data.setdefault((m,k),[]).append(np.stack([correct,prob]))
        data={k:np.stack(v) for k,v in data.items()}
        def compare(name,diff):
            for arch,sl in [('both',slice(None)),('TMC',slice(ns)),('Softmax',slice(ns,None))]:
                for j,metric in enumerate(['uar','true_prob_balanced']):
                    delta=diff[sl,j].mean(0)*100
                    draws=[];pts=[]
                    for c in [0,1]:
                        sel=y==c
                        pts.append(delta[sel].mean())
                        draws.append((w@np.bincount(g[sel],weights=delta[sel],minlength=n))/den[c])
                    l,h=np.quantile(np.mean(draws,0),[.025,.975])
                    effects.append(dict(dataset=d,scope=scope,arch=arch,contrast=name,metric=metric,estimate=np.mean(pts),low=l,high=h,
                                        negative=pts[0],positive=pts[1],affected=int(np.any(abs(diff[sl,j])>1e-7,axis=0).sum())))
                    if arch=='both' and metric=='uar':
                        for sid,src,label,e in zip(ids,groups,y,delta):
                            clips.append(dict(dataset=d,scope=scope,sample_id=sid,source=src,label=label,contrast=name,delta_correct_pp=e))
        for k in (['clear_original','clear_same','mask_same','mask_cross'] if probe else ['clean','triple']):
            for m in methods[1:]:
                compare(k+' '+m+'-base',data[m,k]-data['base',k])
            main={'anchor_probe':'anchor','rank_probe':'capped','shared':'matched','filter_probe':'both','channel_probe':'tav'}[prefix]
            for m in {'anchor_probe':methods[2:],'rank_probe':['unit','zero','permuted'],'shared':['crossed','original'],'filter_probe':['plain','shuffled'],'channel_probe':['diagonal','rotated']}[prefix]:
                compare(k+' '+main+'-'+m,data[main,k]-data[m,k])
        if probe:
            for v in ['clear_','mask_']:
                orig,aa,tt,same,cross=[data['base',v+k] for k in parts]
                for name,diff in [('coupling',same-cross),('joint_loss',orig-same),('audio_loss',orig-aa),('text_loss',orig-tt),
                                  ('excess_loss',aa+tt-orig-same),('text_vs_audio_loss',aa-tt)]:
                    compare(v+name,diff)
write('metrics',records);write('effects',effects);write('clip_effects',clips)
for r in effects:
    if r['arch']=='both' and r['metric']=='uar' and r['contrast'] in ['mask_same matched-crossed','mask_same matched-base','mask_coupling','mask_text_loss','mask_audio_loss','mask_joint_loss','clean matched-base','triple matched-base']:
        print(r['dataset'],r['contrast'],np.round([r[k] for k in ['estimate','low','high','affected']],3))
