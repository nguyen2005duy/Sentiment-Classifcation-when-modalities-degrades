from beam_decode import *
dest=root/'experiments/sibling_speech'
dest.mkdir(exist_ok=True)
used=set(np.r_[np.load(R/'veto_beam.npz')['ids'],np.load(R/'veto_lock.npz')['ids']])
selected={}
for sid,ds,g in zip(ref['sample_id'],ref['dataset'],ref['source_group']):
    if sid in used:continue
    assert man[sid]['split']=='test' and b.source_group(man[sid])==g
    selected.setdefault((ds,g),[]).append(sid)
rng=np.random.default_rng(38147)
keys=sorted(selected)
sids=np.array([rng.choice(selected[k]) for k in keys])
groups=np.array([k[1] for k in keys])
datasets=np.array([k[0] for k in keys])
assert len(sids)==len(set(groups))==605 and (datasets=='MELD').sum()==196
assert set(sids).isdisjoint(used)
assert not set(groups)&set(b.source_group(man[k]) for k in np.r_[ref['fit_ids'],ref['calibration_ids']])
donor_pool={}
for sid in ref['fit_ids']:donor_pool.setdefault(b.source_group(man[sid]),[]).append(sid)
donor_sources=sorted(donor_pool)
def waveforms(i):
    x=audio_clip(sids[i]).astype(float)
    assert len(x)>800 and np.any(x)
    r=np.random.default_rng(8936100+i)
    speech=np.zeros_like(x);picked=[]
    for j in r.permutation(len(donor_sources)):
        sid=str(r.choice(donor_pool[donor_sources[j]]))
        u=audio_clip(sid).astype(float)
        if len(u)<800 or u.std()<1e-8:continue
        speech+=((u-u.mean())/u.std())[(np.arange(len(x))+r.integers(len(u)))%len(u)]
        picked.append(sid)
        if len(picked)==4:break
    assert len(picked)==4
    speech-=speech.mean()
    waves=[x.astype('float32')]+[(x+v/np.linalg.norm(v)*np.linalg.norm(x)*10**(-.25)).astype('float32') for v in [speech]]
    for v in waves[1:]:assert abs(20*np.log10(np.linalg.norm(x)/np.linalg.norm(v-x))-5)<1e-4
    return waves,picked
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
