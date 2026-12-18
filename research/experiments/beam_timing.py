from beam_decode import *
worker=int(sys.argv[1])
run=decoder()
rows=[]
for j in [worker,worker+4]:
    waves,_=inputs(72*j)
    if j<4:
        run(waves,1)
        run(waves,2)
    for mode in (['beam','alignment'] if (j%2)^(j//4) else ['alignment','beam']):
        start=time.perf_counter();cpu=time.process_time()
        if mode=='beam':
            result=run(waves,2)
        else:
            a=run(waves,1)
            q=run(waves,1,5120)
            result=[x+y for x,y in zip(a,q)]
        cost=time.process_time()-cpu
        elapsed=time.perf_counter()-start
        assert len(result)==24 and all(len(t)==2 for t in result)
        rows.append(dict(worker=worker,batch=72*j,method=mode,clips=len(waves),seconds=elapsed,cpu=cost,words=sum(len(t.split()) for r in result for t in r)))
        print(rows[-1])
with (R/f'beam_timing_{worker}.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
