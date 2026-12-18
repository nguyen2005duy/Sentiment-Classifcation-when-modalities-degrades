"""Evaluate saved folded classifiers on the paired speech probe with no retraining."""
from train_directional import b,cache,root,R,torch,np
import sys
torch.set_num_threads(1)
anchor='--anchor' in sys.argv
rank='--rank' in sys.argv
channel='--channel' in sys.argv
out=R/('channel_probe_runs' if channel else 'filter_probe_runs')
if rank:out=R/'rank_probe_runs'
if anchor:out=R/'anchor_probe_runs'
out.mkdir(exist_ok=True)
methods=['t','a','v','ta','tv','av','tav','diagonal','rotated'] if channel else ['plain','protected','permuted','mean','mid','both','shuffled']
if rank:methods=['capped','unit','zero','permuted']
if anchor:methods=['anchor','full','midpoint','pc','average','unpaired','mean','tav','diagonal']
with np.load(cache) as d,np.load(root/'experiments/shared_speech/projected.npz') as z:
    ids=d['ids'];test=d['test'];ix=z['ix'][:256]
    np.testing.assert_array_equal(ids[ix],z['ids'][:256])
    probe=b.Inputs(*[{str(i):z[k][:256,i].copy() for i in range(3)} for k in ['text','audio']],
                   {k:d['v_'+k][ix] for k in ['clean','s1']},torch.device('cpu'))
    normal=b.Inputs(*[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav'],torch.device('cpu'))
for arch in ['TMC','Softmax']:
    for seed in range(42,48 if channel or rank or anchor else 45):
        for m in methods:
            method='plain' if m=='tav' and seed<45 else m
            source='rank' if rank else 'noise' if method in ['plain','protected','permuted','mean'] else 'channel' if channel else 'exact'
            path=R/(source+'_runs')/f'{arch}_{seed}_{method}'
            if anchor:
                if m in ['anchor','full','midpoint','pc','average','unpaired']:path=R/'anchor_runs'/f'{arch}_{seed}_{m}'
                elif m=='mean' and seed>=45:path=R/'mosi_models'/f'{arch}_{seed}_{m}'
                elif m=='diagonal' or (m=='tav' and seed>=45):path=R/'channel_runs'/f'{arch}_{seed}_{m}'
            model=b.MODELS[arch](256,192,128,1,1,1,h=64)
            model.load_state_dict(torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cpu'))
            archive=np.stack([b.infer(model,normal,test,c) for c in [('clean','clean','reference'),('s1','muffled','whisper')]])
            with np.load((R/'anchor_runs'/f'{arch}_{seed}_{m}.npz') if anchor else path.with_suffix('.npz')) as ref:
                np.testing.assert_array_equal(ids[test],ref['sample_id'])
                np.testing.assert_allclose(archive,ref['probabilities'][[0,7]],atol=1e-6)
                if not anchor:assert float(ref['max_error'])<3e-5
            p=np.stack([b.infer(model,probe,np.arange(256),(v,str(a),str(t))) for v in ['clean','s1']
                        for a in range(3) for t in range(3)]).reshape(2,3,3,256,2)
            np.savez_compressed(out/f'{arch}_{seed}_{m}.npz',ids=ids[ix],p=p,archive=archive,test=ids[test],seed=seed,arch=arch,method=m)
        print('verified',arch,seed,len(methods))
