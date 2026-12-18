from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]/'results'
df=pd.concat([pd.read_csv(R/f'beam_timing_{j}.csv') for j in range(4)])
assert len(df)==16 and (df.clips==24).all()
assert sorted(df.batch.unique())==list(range(0,576,72))
out=[]
for metric in ['cpu','seconds']:
    p=df.pivot(index='batch',columns='method',values=metric)
    assert np.isfinite(p).all().all() and (p>0).all().all()
    ratios=p.alignment/p.beam
    out.append(dict(metric=metric,beam_ms=1000*p.beam.mean()/24,alignment_ms=1000*p.alignment.mean()/24,
             ratio=p.alignment.sum()/p.beam.sum(),min_ratio=ratios.min(),max_ratio=ratios.max()))
cost=pd.DataFrame(out)
cost.to_csv(R/'beam_cost.csv',index=False)
print(cost.round(3).to_string(index=False))
