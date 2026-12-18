import sibling_data as original
from sibling_data import *
dest=root/'experiments/severity_speech'
dest.mkdir(exist_ok=True)
torch.set_num_threads(1)
def waveforms(i):
    (x,y),picked=original.waveforms(i)
    with np.load(original.dest/f'audio_{i:04}.npz') as z:
        assert str(z['sid'])==sids[i]
        np.testing.assert_array_equal(z['donors'],picked)
        np.testing.assert_array_equal(z['hashes'],[sha(x),sha(y)])
    r=y.astype(float)-x
    out=[]
    for snr in [0,10]:
        u=(x+r*10**((5-snr)/20)).astype('float32')
        assert abs(20*np.log10(np.linalg.norm(x)/np.linalg.norm(u-x))-snr)<1e-4
        out.append(u)
    return out,picked
if __name__=='__main__':
    j,n=map(int,sys.argv[1:])
    run=decoder()
    for start in range(4*j,len(sids),4*n):
        path=dest/f'decode_{start:04}.json'
        if path.exists():continue
        waves=[];pairs=[];items=[]
        for i in range(start,min(start+4,len(sids))):
            xx,donors=waveforms(i)
            waves.extend(xx)
            items.append(dict(sid=str(sids[i]),hashes=[sha(v) for v in xx],donors=donors))
            for x in xx:
                for h in [i%2,1-i%2]:pairs.append(np.pad(x,(5120*h,0)))
        greedy=run(pairs,1);beam=run(waves,2)
        for k,item in enumerate(items):
            item['text']=[]
            for h in range(2):
                pos=2*k+h
                item['text'].extend([greedy[2*pos+(a^(k%2))][0] for a in range(2)]+beam[pos])
        path.with_suffix('.tmp').write_text(json.dumps(items))
        path.with_suffix('.tmp').replace(path)
        print('decoded',start)
