from repair_analysis import R,np,pd
from rapidfuzz.distance import Levenshtein
import csv,re,json,sys
root=R.parents[1];E=root/'experiments'
with (root/'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv').open() as f:
    manifest={v['sample_id']:v for v in csv.DictReader(f)}
def tokens(s):return re.findall("[a-z0-9']+",s.lower())
for src in sys.argv[1:]:
    train=src=='utility'
    z=np.load(R/('coupling_utility.npz' if train else f'veto_{src}.npz'))
    if train:
        ref=np.load(R/'submission_benchmark.npz')
        assert set(z['ids'])<=set(ref['calibration_ids']) and set(z['ids']).isdisjoint(ref['fit_ids'])
    ids=[];scores=[];errors=[];words=[];size=[];changed=[];updates=[]
    for start in range(0,len(z['ids']),4):
        rows=json.loads((E/f'{src}_speech/decode_{start:04}.json').read_text())
        with np.load(E/f'asrscore/{src}_{start:04}.npz') as f:
            np.testing.assert_array_equal([row['sid'] for row in rows],f['ids'])
            ids.extend(f['ids']);scores.extend(f['score']);size.extend(f['size'])
            for j,row in enumerate(rows):
                ref=tokens(manifest[row['sid']]['transcript'])
                words.append(len(ref))
                stride=2 if train else 4
                old=np.array(row['text']).reshape(-1,stride)[:,:2]
                new=f['fresh'][j] if 'fresh' in f else old
                flag=old!=new
                if 'changed' in f:np.testing.assert_array_equal(flag,f['changed'][j])
                changed.append(flag)
                for h,o in zip(*np.where(flag)):updates.append([int(start+j),int(h),int(o),str(new[h,o])])
                errors.append([[Levenshtein.distance(ref,tokens(t)) for t in pair] for pair in new])
    np.testing.assert_array_equal(ids,z['ids'])
    assert np.shape(scores)==np.shape(errors)==np.shape(size)==(len(ids),z['p'].shape[-2],2)
    assert np.isfinite(scores).all()
    (E/f"asrscore/{src}_changes.json").write_text(json.dumps(updates))
    out=dict(changed=np.array(changed).transpose(2,1,0),ids=ids,source=z['source'],dataset=z['dataset'],score=np.array(scores).transpose(2,1,0),size=np.array(size).transpose(2,1,0))
    if train:out.update(label=z['label'],errors=np.array(errors).transpose(2,1,0),words=words)
    np.savez_compressed(E/f'asrscore/{src}_joined.npz',**out)
    if not train:np.savez_compressed(R/f'asrscore_audit_{src}.npz',ids=ids,errors=np.array(errors).transpose(2,1,0),words=words)
    print(src,len(ids),np.size(scores),'changed',len(updates))
