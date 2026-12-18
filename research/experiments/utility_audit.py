from utility_data import *
import pandas as pd
from collections import Counter
rows=[]
train=set(sids);train_groups=set(groups)
schedules=['replication_audio','holdout_speech']
for src in schedules:
    if src=='replication_audio':
        z=np.load(R/'beam.npz')
        donors=[np.load(root/f'experiments/replication_audio/{i:04}.npz')['donors'].tolist() for i in range(len(z['ids']))]
    else:
        z=np.load(R/'holdout.npz')
        donors=[np.load(root/f'experiments/holdout_speech/audio_{i:04}.npz')['donors'].tolist() for i in range(len(z['ids']))]
    for ds in np.unique(z['dataset']):
        take=z['dataset']==ds
        assert train_groups.isdisjoint(z['source'][take])
        d=[donors[i] for i in np.flatnonzero(take)]
        seen=[len(train.intersection(x)) for x in d]
        seen_group=[len(train_groups.intersection(b.source_group(man[s]) for s in x)) for x in d]
        if src=='holdout_speech':assert sum(seen_group)==0
        rows.append(dict(split=src,dataset=ds,clips=len(d),foreground_overlap=0,with_training_clip_in_background=sum(k>0 for k in seen),with_training_source_in_background=sum(k>0 for k in seen_group),distinct_clips=len(train.intersection(sum(d,[])))))
files=sorted(dest.glob('decode_*.json'))
items=sum([json.loads(f.read_text()) for f in files],[])
assert [r['sid'] for r in items]==list(sids)
assert all(len(r['text'])==6 for r in items)
print('source count',len(sids),'unique decode rows',len(set(r['sid'] for r in items)))
df=pd.DataFrame(rows)
df.to_csv(R/'utility_exposure.csv',index=False)
print(df.to_string(index=False))
