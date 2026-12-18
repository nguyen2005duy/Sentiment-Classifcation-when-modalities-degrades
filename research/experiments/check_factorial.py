"""Independent cross-check of aggregate metrics and input order."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
r=Path(__file__).resolve().parents[1]/'results'
df=pd.read_csv(r/'factorial_metrics.csv')
old=json.loads((r/'submission_benchmark.json').read_text())
assert len(df)==330 and not df.duplicated(['model','seed','dataset','condition']).any()
assert np.isfinite(df.select_dtypes('number')).all().all()
for model,t in df.groupby('model'):
    b=np.load(r/f'factorial_{model}.npz')
    for row in t.itertuples():
        i=b['seeds'].tolist().index(row.seed)
        j=b['condition'].tolist().index(row.condition)
        m=b['dataset']==row.dataset
        pred=b['probabilities'][i,j,m].argmax(-1)
        y=b['label'][m]
        np.testing.assert_allclose([balanced_accuracy_score(y,pred),f1_score(y,pred,average='macro')],
                                   [row.uar,row.macro_f1],atol=1e-8)
    if model.startswith('TMC_'):
        continue
    for ds,sub in t.groupby('dataset'):
        for k,j in enumerate([0,1,2,3,None,None,4,5,6,7,8]):
            if j is None:
                continue
            lookup=old['metrics'][ds][model][list(old['conditions'])[j]]
            block=sub[sub.condition==b['condition'][k]]
            for metric in ['acc2','uar','macro_f1','ece']:
                np.testing.assert_allclose(block[metric].mean(),lookup[metric]['mean'],atol=1e-5)
print('Verified all 330 rows, including original benchmark metrics on nine overlapping inputs.')
