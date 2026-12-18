from enhance_data import sample,decoder,dest,R,sha,np,time,json,root,sys
from run_real_masked_asr_eval_gpu import normalize_text
import pandas as pd
def archived(i,h):
    if i<342:sub,j,n,k='holdout_speech',i,4,4*h+1
    elif i<928:sub,j,n,k='offset_speech',i-342,8,h
    else:sub,j,n,k='alignment_mosi',i-928,8,2*h+1
    r=json.loads((root/f'experiments/{sub}/decode_{j-j%n:04}.json').read_text())[j%n]
    return r['sid'],r['hashes'][h],r['text'][k],sub
run=decoder()
rows=[]
for start in range(0,1584,80):
    pairs=[];items=[]
    for i in range(start,start+8):
        sid,waves=sample(i)
        for h,x in enumerate(waves):
            key,digest,old,sub=archived(i,h)
            assert key==sid and digest==sha(x)
            items.append((sid,h,old,sub));pairs.append(x)
    t=time.perf_counter()
    pred=run(pairs,1,5120)
    ms=1000*(time.perf_counter()-t)/len(pred)
    for (sid,h,old,sub),q in zip(items,pred,strict=True):
        rows.append(dict(sid=sid,h=h,sub=sub,start=start,decode_ms=ms,raw_same=int(old==q[0]),same=int(normalize_text(old)==normalize_text(q[0]))))
    print(start)
d=pd.DataFrame(rows)
d.to_csv(R/'enhance_repeat.csv',index=False)
print(d.groupby('sub').same.agg(['sum','count','mean']))
