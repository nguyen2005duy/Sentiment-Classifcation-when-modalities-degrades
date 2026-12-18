"""Matched-batch WER control where full-coverage enhancement reduced white-noise WER."""
from enhance_data import decoder,transfer,dest,sha,np,sys,json,R
from run_real_masked_asr_eval_gpu import normalize_text
from run_paired_whisper_wer import Levenshtein
import pandas as pd
if len(sys.argv)>1:
    j,n=map(int,sys.argv[1:])
    run=decoder()
    for start in range(8*j,656,8*n):
        path=dest/f'matched_{start:04}.json'
        if path.exists():continue
        waves=[];items=[]
        for i in range(start,start+8):
            for h,x in enumerate(transfer.waves(i)):
                items.append(dict(sid=transfer.ids[i],h=h,sha=sha(x)))
                waves.append(x)
        for item,q in zip(items,run(waves,1,5120),strict=True):item['text']=q[0]
        path.with_suffix('.tmp').write_text(json.dumps(items))
        path.with_suffix('.tmp').replace(path)
        print(start)
else:
    raw=pd.read_csv(R/'enhance_audit.csv').query("split=='alignment_mosi'").reset_index(drop=True)
    z=np.load(R/'alignment_mosi.npz')
    rows=sum([json.loads((dest/f'matched_{start:04}.json').read_text()) for start in range(0,656,8)],[])
    for key in ['sid','sha','h']:np.testing.assert_array_equal(raw[key],[r[key] for r in rows])
    raw['matched']=[Levenshtein.distance(normalize_text(transfer.rows[i//2]['text']),normalize_text(r['text'])) for i,r in enumerate(rows)]
    raw.to_csv(R/'enhance_mosi_matched.csv',index=False)
    names,idx=np.unique(z['source'],return_inverse=True)
    w=np.random.default_rng(89216).multinomial(31,np.ones(31)/31,12000)[:,idx]
    for c,t in raw.groupby('condition'):
        diff=t.enhanced.to_numpy()-t.matched.to_numpy()
        b=100*(w@diff)/(w@t.words.to_numpy())
        print(c,'wer',100*t.matched.sum()/t.words.sum(),'delta',100*diff.sum()/t.words.sum(),'99% interval',np.percentile(b,[.5,99.5]))
