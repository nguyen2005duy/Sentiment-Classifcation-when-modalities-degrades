from train_directional import b,cache,R,torch,np,json,sys,subprocess,SimpleNamespace
from anchor_train import views
dest=R/'silent_runs'
dest.mkdir(exist_ok=True)
def train(seed):
    torch.set_num_threads(1)
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    with np.load(cache) as d:
        y,emo,fit,val,test=[d[k] for k in ['y','emo','fit','val','test']]
        raw=[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav']
        ids=d['ids'][test]
    raw[1]={k:np.zeros_like(v) for k,v in raw[1].items()}
    inp=b.Inputs(*raw,torch.device('cpu'))
    for arch in ['TMC','Softmax']:
        path=dest/f'{arch}_{seed}_silent.npz'
        if path.exists():continue
        model=b.train_model(arch,seed,inp,fit,val,y,emo,args)
        p=np.stack([b.infer(model,inp,test,c) for c in views])
        np.testing.assert_array_equal(p[0],p[2])
        with np.load(R/'directional_runs'/f'{arch}_{seed}_base.npz') as ref:
            np.testing.assert_array_equal(ids,ref['sample_id'])
            np.savez_compressed(path,sample_id=ids,condition=ref['condition'],probabilities=p,seed=seed,method='silent',arch=arch)
        torch.save(model.state_dict(),path.with_suffix('.pt'))
        print('Saved',path.name)
if __name__=='__main__':
    if len(sys.argv)>1:train(int(sys.argv[1]))
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(s)]) for s in range(42,48)]
        codes=[j.wait() for j in jobs]
        if any(codes):raise RuntimeError(codes)
