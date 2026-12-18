"""Replay baseline and missing mean-filter seeds under the archived recipe."""
from train_directional import b,cache,R,torch,np,json,sys,subprocess,SimpleNamespace
from noise_train import fold
out=R/'mosi_models'
out.mkdir(exist_ok=True)
def worker(seed):
    torch.set_num_threads(1)
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    with np.load(cache) as d:
        y,emo,fit,val,test=[d[k] for k in ['y','emo','fit','val','test']]
        raw=[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav']
        ids=d['ids'][test]
    normal=b.Inputs(*raw,torch.device('cpu'))
    fs=np.load(R/'noise_filters.npz')
    for method in ['base','mean']:
        if seed<45 and method=='mean':continue
        mat={k:torch.tensor(fs[k+'_mean']) for k in 'tav'}
        inp=normal if method=='base' else b.Inputs(*[{k:x@mat[c].numpy() for k,x in r.items()} for c,r in zip('tav',raw)],torch.device('cpu'))
        for arch in ['TMC','Softmax']:
            path=out/f'{arch}_{seed}_{method}.pt'
            if path.exists():continue
            model=b.train_model(arch,seed,inp,fit,val,y,emo,args)
            cond=[('clean','clean','reference'),('s1','muffled','whisper')]
            old=np.stack([b.infer(model,inp,test,c) for c in cond])
            if method!='base':fold(model,arch,mat)
            else:
                with np.load(R/'directional_runs'/path.with_suffix('.npz').name) as ref:
                    np.testing.assert_array_equal(ids,ref['sample_id'])
                    np.testing.assert_allclose(old,ref['probabilities'][[0,7]],atol=1e-4)
            p=np.stack([b.infer(model,normal,test,c) for c in cond])
            np.testing.assert_allclose(p,old,atol=2e-5)
            torch.save(model.state_dict(),path)
            np.savez_compressed(path.with_suffix('.npz'),sample_id=ids,probabilities=p)
            print('Verified',path.name)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:
        for s in [42,45]:
            jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(i)]) for i in range(s,s+3)]
            codes=[j.wait() for j in jobs]
            if any(codes):raise RuntimeError(codes)
