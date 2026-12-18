from train_directional import b,cache,R,torch,np,json,sys,subprocess,SimpleNamespace
from noise_train import fold
from anchor_train import views
out=R/'drift_runs'
out.mkdir(exist_ok=True)
methods=['contrast','white','speech','span','random']
archs=['TMC','Softmax']
def worker(seed):
    torch.set_num_threads(1)
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    with np.load(cache) as d:
        y,emo,fit,val,test=[d[k] for k in ['y','emo','fit','val','test']]
        raw=[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav']
        ids=d['ids'][test]
    normal=b.Inputs(*raw,torch.device('cpu'))
    fs=np.load(R/'drift_filters.npz')
    for method in methods:
        F=fs[method]
        inp=b.Inputs(raw[0],{k:x@F for k,x in raw[1].items()},raw[2],torch.device('cpu'))
        for arch in archs:
            path=out/f'{arch}_{seed}_{method}.npz'
            if path.exists():continue
            model=b.train_model(arch,seed,inp,fit,val,y,emo,args)
            before=b.infer(model,inp,test,views[7])
            fold(model,arch,{'a':torch.tensor(F)})
            p=np.stack([b.infer(model,normal,test,c) for c in views])
            np.testing.assert_allclose(p[7],before,atol=2e-5,rtol=2e-5)
            with np.load(R/'directional_runs'/f'{arch}_{seed}_base.npz') as ref:
                np.testing.assert_array_equal(ids,ref['sample_id'])
                np.savez_compressed(path,sample_id=ids,condition=ref['condition'],probabilities=p,seed=seed,method=method,arch=arch,
                                    max_error=np.max(abs(p[7]-before)))
            torch.save(model.state_dict(),out/(path.stem+'.pt'))
            print('Saved',path.name)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]) for s in range(42,48)]
        codes=[j.wait() for j in jobs]
        if any(codes):raise RuntimeError(codes)
