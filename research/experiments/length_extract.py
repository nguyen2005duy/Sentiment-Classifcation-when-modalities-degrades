from repair_analysis import R,np
import json
def load(folder):
    rows=[row for f in sorted((R.parents[1]/'experiments'/folder).glob('decode_*.json')) for row in json.loads(f.read_text())]
    d={r['sid']:[len(x.split()) for x in r['text']] for r in rows}
    assert len(rows)==len(d)
    return d
data={}
for src in ['utility','beam','holdout','lock','sibling']:
    ids=np.load(R/('utility_fit.npz' if src=='utility' else 'veto_'+src+'.npz'))['ids']
    if src=='utility':
        assert len(ids)==284 and set(ids)<=set(np.load(R/'submission_benchmark.npz')['calibration_ids'])
    if src=='beam':
        d,e=load('offset_matched'),load('offset_speech')
        x=np.array([[d[k],e[k]] for k in ids])
    else:
        d=load(src+'_speech')
        x=np.array([d[k] for k in ids]).reshape(len(ids),-1,2 if src=='utility' else 4)[:,:,:2].transpose(0,2,1)
    assert set(ids)==set(d)
    data[src]=x.transpose(1,2,0);data[src+'_ids']=ids
    print(src,x.shape)
np.savez_compressed(R/'length_counts.npz',**data)
