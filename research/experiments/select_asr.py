"""Lock the candidate from development scores before evaluating the test data."""
import time,json
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
for _ in range(3000):
    if all((R/f'asr_dev_{a}.json').exists() for a in ['TMC','Softmax']): break
    time.sleep(1)
d=pd.concat([pd.read_json(R/f'asr_dev_{a}.json') for a in ['TMC','Softmax']],ignore_index=True)
assert len(d)==60 and not d.duplicated(['method','seed','arch']).any() and d.notna().all().all()
assert (d.groupby('method').size()==6).all()
m=d.groupby('method')[['clean','filtered','noise']].mean()
m['score']=m.mean(axis=1)
m['eligible']=m.clean>=m.loc['base','clean']-.005
m=m.sort_values('score',ascending=False)
print(m)
pick=m[m.eligible].index[0]
m.to_csv(R/'asr_development.csv')
p=R/'asr_pick.json'
lock=dict(pick=pick,score=float(m.loc[pick,'score']),rule='mean clean, filtered and noisy development UAR, clean floor baseline minus 0.005')
if p.exists():
    assert json.loads(p.read_text())==lock
else:
    p.with_suffix('.tmp').write_text(json.dumps(lock,indent=2))
    p.with_suffix('.tmp').replace(p)
print('Locked',pick)
