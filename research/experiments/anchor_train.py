"""Fit then verify folded rank-one classifiers on MOSEI development before testing."""
from train_directional import b,cache,R,torch,np,json,sys,subprocess,SimpleNamespace
from noise_train import fold
import csv
out=R/'anchor_runs'
out.mkdir(exist_ok=True)
methods=['anchor','full','midpoint','pc','average','unpaired']
archs=['TMC','Softmax']
views=[('s1' if 'V' in c else 'clean','muffled' if 'A' in c else 'clean','whisper' if 'T' in c else 'reference')
       for c in ['C','V','A','T','VA','VT','AT','VAT']]
views+=list(b.CONDITIONS.values())[6:9]+[('s3','clean','reference'),('dark','clean','reference'),
        ('clean','clean','noisy_whisper'),('s3','muffled','noisy_whisper'),('dark','muffled','noisy_whisper')]
def worker(seed,test_only):
    torch.set_num_threads(1)
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    with np.load(cache) as d:
        y,emo,fit,val,test=[d[k] for k in ['y','emo','fit','val','test']]
        raw=[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav']
        ids=d['ids']
    normal=b.Inputs(*raw,torch.device('cpu'))
    fs=np.load(R/'anchor_filters.npz')
    dev=[]
    for m in methods+['base','mean','tav','diagonal']:
        if m in methods and not test_only:
            mat={k:torch.tensor(fs[k+'_'+m]) for k in 'tav'}
            inp=b.Inputs(*[{k:x@mat[c].numpy() for k,x in r.items()} for c,r in zip('tav',raw)],torch.device('cpu'))
        for arch in archs:
            path=out/f'{arch}_{seed}_{m}.pt'
            if m not in methods:
                name='plain' if m=='tav' and seed<45 else m
                folder='mosi_models' if m=='base' or (m=='mean' and seed>=45) else 'noise_runs' if name in ['mean','plain'] else 'channel_runs'
                path=R/folder/f'{arch}_{seed}_{name}.pt'
            if test_only or path.exists():
                net=b.MODELS[arch](256,192,128,1,1,1,h=args.width)
                net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            else:
                net=b.train_model(arch,seed,inp,fit,val,y,emo,args)
                pre=b.infer(net,inp,val,views[7])
                fold(net,arch,mat)
                np.testing.assert_allclose(pre,b.infer(net,normal,val,views[7]),atol=2e-5)
                torch.save(net.state_dict(),path)
                print('Folded',path.name)
            if test_only:
                p=np.stack([b.infer(net,normal,test,c) for c in views])
                with np.load(R/'directional_runs'/f'{arch}_{seed}_base.npz') as ref:
                    np.testing.assert_array_equal(ref['sample_id'],ids[test])
                    if m=='base':np.testing.assert_allclose(p,ref['probabilities'],atol=1e-4)
                    np.savez_compressed(out/f'{arch}_{seed}_{m}.npz',sample_id=ids[test],condition=ref['condition'],
                                        probabilities=p,seed=seed,method=m,arch=arch)
            else:
                for j in [0,7]:
                    res=b.scores(y[val],b.infer(net,normal,val,views[j]))
                    if j==0:base=res['uar']
                    dev.append(dict(seed=seed,arch=arch,method=m,condition=['clean','triple'][j==7],gap=base-res['uar'],**res))
    if dev:
        with (out/f'validation_{seed}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=dev[0]);w.writeheader();w.writerows(dev)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]),'--test' in sys.argv)
    else:
        for option in [[],['--test']]:
            for seed in range(42,48,2):
                jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]+option) for s in range(seed,seed+2)]
                codes=[j.wait() for j in jobs]
                if any(codes):raise RuntimeError(codes)
