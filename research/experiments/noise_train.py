from train_directional import b,cache,R,torch,np,json,sys,subprocess,SimpleNamespace
from rank_loss import ranking
from functools import partial
rank='--rank' in sys.argv
exact='--exact' in sys.argv
channel='--channel' in sys.argv
out=R/('exact_runs' if exact else 'noise_runs')
if channel:out=R/'channel_runs'
if rank:out=R/'rank_runs'
out.mkdir(exist_ok=True)
methods=['mid','both','shuffled'] if exact else ['plain','protected','permuted','mean']
if channel:methods=['t','a','v','ta','tv','av','tav','diagonal','rotated']
if rank:methods=['capped','unit','zero','permuted']
def fold(model,arch,mat):
    with torch.no_grad():
        for k,M in mat.items():
            layer=getattr(model,('enc_' if arch=='TMC' else 'p')+k)[0]
            w=layer.weight[:,:len(M)]
            w.copy_(w@M.T)
def worker(seed):
    torch.set_num_threads(1)
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    with np.load(cache) as d:
        y,emo,fit,val,test=[d[k] for k in ['y','emo','fit','val','test']]
        raw=[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav']
        ids=d['ids'][test]
    normal=b.Inputs(*raw,torch.device('cpu'))
    fs=np.load(R/('exact_filters.npz' if exact else 'noise_filters.npz'))
    views=[('s1' if 'V' in c else 'clean','muffled' if 'A' in c else 'clean','whisper' if 'T' in c else 'reference')
           for c in ['C','V','A','T','VA','VT','AT','VAT']]
    views+=list(b.CONDITIONS.values())[6:9]+[('s3','clean','reference'),('dark','clean','reference'),
        ('clean','clean','noisy_whisper'),('s3','muffled','noisy_whisper'),('dark','muffled','noisy_whisper')]
    for method in methods:
        if rank:
            args.margin_loss=partial(ranking,method)
            mat={k:torch.eye(len(fs[k+'_plain'])) for k in 'tav'}
        elif channel:
            if method=='tav' and seed<45:continue
            mat={}
            for k,x in zip('tav',raw):
                M=fs[k+'_plain']
                if method=='diagonal':
                    orig,deg=[x[c][fit].astype(float) for c in {'t':['reference','whisper'],'a':['clean','muffled'],'v':['clean','s1']}[k]]
                    c=((orig+deg)/2).var(0)
                    c+=.01*c.mean()
                    M=np.diag(c/(c+((orig-deg)**2).mean(0))).astype('float32')
                elif method=='rotated':
                    idx=np.random.default_rng(282).permutation(len(M))
                    M=M[idx][:,idx]
                elif k not in method:M=np.eye(len(M),dtype='float32')
                mat[k]=torch.tensor(M)
        else:mat={k:torch.tensor(fs[k+'_'+method]) for k in 'tav'}
        inp=b.Inputs(*[{k:x@mat[c].numpy() for k,x in r.items()} for c,r in zip('tav',raw)],torch.device('cpu'))
        for arch in ['TMC','Softmax']:
            path=out/f'{arch}_{seed}_{method}.npz'
            if path.exists():continue
            model=b.train_model(arch,seed,inp,fit,val,y,emo,args)
            before=b.infer(model,inp,test,views[7])
            fold(model,arch,mat)
            p=np.stack([b.infer(model,normal,test,c) for c in views])
            np.testing.assert_allclose(p[7],before,atol=2e-5,rtol=2e-5)
            with np.load(R/'directional_runs'/f'{arch}_{seed}_base.npz') as ref:
                np.testing.assert_array_equal(ids,ref['sample_id'])
                np.savez_compressed(path,sample_id=ids,condition=ref['condition'],probabilities=p,seed=seed,method=method,arch=arch,
                                    max_error=np.max(abs(p[7]-before)))
            torch.save(model.state_dict(),out/(path.stem+'.pt'))
            print('Saved',path,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1].isdigit():worker(int(sys.argv[1]))
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]+sys.argv[1:]) for s in range(42,48 if channel or rank else 45)]
        codes=[j.wait() for j in jobs]
        if any(codes):raise RuntimeError(codes)
