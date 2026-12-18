"""Cross-check scores with sklearn, and repeat critical contrasts on uncapped clips."""
import numpy as np,csv,json
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score,f1_score
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
def rows(k):
    with (R/f'shared_{k}.csv').open() as f:return list(csv.DictReader(f))
audit=rows('audit')
metrics=rows('metrics')
effects=rows('effects')
z=np.load(root/'experiments/shared_speech/projected.npz')
ids=z['ids']
np.testing.assert_array_equal(ids,[r['sample_id'] for r in audit])
np.testing.assert_array_equal(z['hashes'],[[r['sha_'+x] for x in ['orig','A','B']] for r in audit])
assert set(z['source'][:256]).isdisjoint(z['source'][256:])
assert len(metrics)==72*24
assert len(set((r['dataset'],r['method'],r['seed'],r['arch'],r['condition']) for r in metrics))==len(metrics)
check=[]
for d in ['CMU-MOSEI','MELD']:
    mask=z['dataset'][:256]==d
    for subset in ['all','below_cap']:
        take=mask & (np.array([int(r['samples']) for r in audit[:256]]) < (160001 if subset=='all' else 160000))
        y=z['label'][:256][take]
        for arch in ['TMC','Softmax']:
            for method in ['base','balanced','brier','matched','crossed','original']:
                for seed in range(42,48):
                    with np.load(R/'shared_runs'/f'{arch}_{seed}_{method}.npz') as f:
                        p=f['p'][1]
                    for name,pairs in [('mask_same',[(1,1),(2,2)]),('mask_cross',[(1,2),(2,1)])]:
                        pred=[p[i,j][take].argmax(1) for i,j in pairs]
                        uar=np.mean([balanced_accuracy_score(y,q) for q in pred])*100
                        f1=np.mean([f1_score(y,q,average='macro') for q in pred])*100
                        if subset=='all':
                            match,=[r for r in metrics if (r['dataset'],r['method'],r['seed'],r['arch'],r['condition'])==(d,method,str(seed),arch,name)]
                            np.testing.assert_allclose([uar,f1],[float(match[k]) for k in ['uar','macro_f1']],atol=1e-6)
                        check.append(dict(dataset=d,subset=subset,n=len(y),arch=arch,method=method,seed=seed,condition=name,uar=uar,macro_f1=f1))
        def get(m,c='mask_same'):
            return np.mean([r['uar'] for r in check if r['dataset']==d and r['subset']==subset and r['method']==m and r['condition']==c])
        for k,x in [('mask_coupling',get('base')-get('base','mask_cross')),('mask_same matched-crossed',get('matched')-get('crossed')),('mask_same matched-base',get('matched')-get('base'))]:
            if subset=='all':
                a,=[r for r in effects if (r['dataset'],r['arch'],r['contrast'],r['metric'])==(d,'both',k,'uar')]
                np.testing.assert_allclose(x,float(a['estimate']),atol=1e-6)
            print(d,subset,len(y),k,round(x,4))
with (R/'shared_sensitivity.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=check[0]);w.writeheader();w.writerows(check)
print('Verified waveform identities, split groups, UAR, macro-F1 and primary effects')
