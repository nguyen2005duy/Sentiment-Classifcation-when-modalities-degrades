"""Validate source-disjoint MOSI splits and baseline metric calculations."""
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_feature_baselines import metrics

rows = [json.loads(line) for line in (ROOT/'data/manifests/mosi.jsonl').read_text().splitlines()]
groups = {split:{r['source_video_id'] for r in rows if r['split']==split} for split in ('train','valid','test')}
for a,b in (('train','valid'),('train','test'),('valid','test')):
    assert not (groups[a]&groups[b]),f'Source-video leakage: {a}/{b}'
assert len({r['sample_id'] for r in rows})==len(rows)==2199
assert all((ROOT/r['video_path']).is_file() for r in rows)
for file in (ROOT/'results').glob('mosi_*/predictions_*.npz'):
    data = np.load(file,allow_pickle=False)
    truth = data['y']
    for name in (key for key in data.files if key not in ('y','ids','sample_id')):
        pred = data[name]
        assert np.isfinite(pred).all(),f'Non-finite predictions: {file}/{name}'
        result = metrics(truth,pred)
        assert np.isclose(result['acc2_nonnegative'],accuracy_score(truth>=0,pred>=0))
        assert np.isclose(result['weighted_f1_nonnegative'],f1_score(truth>=0,pred>=0,average='weighted'))
        mask = truth!=0
        assert np.isclose(result['weighted_f1_exclude_zero'],f1_score(truth[mask]>0,pred[mask]>0,average='weighted'))
report = dict(mosi_clips=len(rows),source_video_counts={s:len(g) for s,g in groups.items()},
              source_splits_disjoint=True,all_video_paths_exist=True,neural_metrics_verified_against_sklearn=True)
pilot=ROOT/'results/meld_attention_pilot/pilot_summary.json'
if pilot.exists():
    summary=json.loads(pilot.read_text())
    metadata=[json.loads(line) for line in (ROOT/'data/processed/meld_pilot.jsonl').read_text().splitlines()]
    with np.load(ROOT/'data/processed/meld_pilot.npz',allow_pickle=False) as features:
        assert list(features['sample_id'])==[row['sample_id'] for row in metadata]
        assert len(metadata)==300
        assert all(np.sum(features['split']==split)==100 for split in ('train','dev','test'))
        test_ids=features['sample_id'][features['split']=='test'].copy()
    for run in summary['runs']:
        file=pilot.parent/f"{run['modalities']}_{run['training']}_{run['seed']}_predictions.npz"
        with np.load(file,allow_pickle=False) as predictions:
            assert np.array_equal(predictions['sample_id'],test_ids)
            for condition,score in run['conditions'].items():
                y,pred=predictions['y'],predictions[condition]
                assert np.isfinite(pred).all()
                assert np.isclose(score['accuracy'],accuracy_score(y,pred))
                assert np.isclose(score['macro_f1'],f1_score(y,pred,labels=range(7),average='macro',zero_division=0))
    report['meld_pilot_prediction_metrics_verified']=True
    report['meld_pilot_official_split_counts']={'train':100,'dev':100,'test':100}
(ROOT/'results/data_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
