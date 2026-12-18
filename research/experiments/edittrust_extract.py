import csv,json,re,sys
from collections import Counter
from repair_analysis import R,np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
root=R.parents[1];E=root/'experiments'
ref=np.load(R/'submission_benchmark.npz')
with (root/'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv').open() as f:
    man={r['sample_id']:r for r in csv.DictReader(f)}
tokens=lambda s:re.findall("[a-z0-9']+",s.lower())
def terms(w):return w+[' '.join(p) for p in zip(w,w[1:])]
def load(folder):
    rows=[r for f in sorted((E/folder).glob('decode_*.json')) for r in json.loads(f.read_text())]
    d={r['sid']:r['text'] for r in rows}
    assert len(rows)==len(d)
    return d
def pairs(src,ids):
    if src=='beam':
        a,b=load('offset_matched'),load('offset_speech')
        return [[(tokens(u),tokens(v)) for u,v in zip(a[k],b[k],strict=True)] for k in ids]
    d=load(src if src=='alignment_mosi' else src+'_speech')
    step=2 if src in ['utility','alignment_mosi'] else 4
    assert set(d)==set(ids)
    return [[(tokens(d[k][i]),tokens(d[k][i+1])) for i in range(0,len(d[k]),step)] for k in ids]
fit=ref['fit_ids']
f=np.load(E/'features_roberta_sent.npz',allow_pickle=True)
labels=dict(zip(f['sample_id'],f['sent_bin']))
def group(k):
    assert man[k]['split']=='train' and man[k]['source_dataset']=='CMU-MOSEI'
    return 'MOSEI/'+man[k]['original_sample_id'].split('$_$')[0]
groups=set(map(group,fit))
train=np.load(R/'coupling_utility.npz')
assert set(train['ids'])<=set(ref['calibration_ids']) and not groups.intersection(train['source'])
np.testing.assert_array_equal(list(map(group,train['ids'])),train['source'])
docs=[tokens(man[k]['transcript']) for k in fit]
vec=CountVectorizer(analyzer=terms,min_df=3,binary=True)
X=vec.fit_transform(docs)
clf=LogisticRegression(C=.25,class_weight='balanced',max_iter=1000,tol=1e-8).fit(X,[labels[k] for k in fit])
assert clf.n_iter_.max()<1000 and list(clf.classes_)==[0,1]
coef=dict(zip(vec.get_feature_names_out(),clf.coef_[0]))
df=Counter(t for w in docs for t in set(terms(w)))
def features(a,b):
    other=set(terms(b));out={}
    for size in [1,2]:
        for i in range(len(a)-size+1):
            u=a[i:i+size];term=' '.join(u)
            if term in other or term not in coef:continue
            support=int(i>0 and a[i-1] in other)+int(i+size<len(a) and a[i+size] in other)
            row=[size,np.log1p(df[term]),np.mean([np.log1p(df[t]) for t in u]),support,(len(a)-len(b))/(1+len(a)+len(b))]
            if term not in out or support>out[term][3]:out[term]=row
    return out
def disputed(a,b):
    d=features(a,b);e=features(b,a)
    assert not d.keys()&e.keys()
    return {**d,**e}
def extract(src,ids,z):
    xs=[];weights=[];matches=[];indices=[];where=[]
    H=z['p'].shape[-2]
    for i,(k,clips) in enumerate(zip(ids,pairs(src,ids),strict=True)):
        assert len(clips)==H
        # Diagnostic targets are written separately. No evaluation target enters the feature matrix.
        gold=set(terms(tokens(man[k]['transcript']))) if k in man else None
        for h,(a,b) in enumerate(clips):
            d=disputed(a,b)
            if i<8:assert d==disputed(b,a)
            for term,row in d.items():
                xs.append(row);weights.append(coef[term]);matches.append(-1 if gold is None else int(term in gold))
                indices.append(h*len(ids)+i);where.append(i)
    np.savez_compressed(R/f'edittrust_{src}.npz',ids=ids,x=xs,w=weights,index=indices,H=H,source=z['source'])
    np.savez_compressed(R/f'edittrust_targets_{src}.npz',match=matches,ids=ids)
    print(src,len(ids),len(xs))
print('fit',X.shape)
if __name__=='__main__':
    extract('utility',train['ids'],train)
    for src in ['beam','holdout','lock','sibling','severity','alignment_mosi']:
        z=np.load(R/f'veto_{src}.npz')
        assert not (groups|set(train['source']))&set(z['source'])
        extract(src,z['ids'],z)
