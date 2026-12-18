from babble_features import *
from beam_decode import decoder
dest=root/'experiments/lock_speech'
dest.mkdir(exist_ok=True)
if __name__=='__main__':
    j,n=map(int,sys.argv[1:])
    run=decoder()
    for start in range(j*8,384,n*8):
        path=dest/f'decode_{start:04}.json'
        if path.exists():continue
        waves=[];pairs=[];items=[]
        for i in range(start,start+8):
            x,donors=generate(i)
            with np.load(cache/f'audio_{i:04}.npz') as f:
                assert sha(x)==str(f['hashes']) and str(f['sid'])==ids[i]
                np.testing.assert_array_equal(donors,f['donors'])
            waves.append(x)
            for h in [i%2,1-i%2]:pairs.append(np.pad(x,(5120*h,0)))
            items.append(dict(sid=str(ids[i]),sha=sha(x)))
        greedy=run(pairs,1);beam=run(waves,2)
        for k,item in enumerate(items):
            item['text']=[greedy[2*k+(h^(k%2))][0] for h in range(2)]+beam[k]
        path.with_suffix('.tmp').write_text(json.dumps(items))
        path.with_suffix('.tmp').replace(path)
        print('decoded',start)
