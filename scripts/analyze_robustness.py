"""Paired MAE effects with source-video cluster bootstrap confidence intervals.

Seeds are averaged per clip; video-level resampling retains correlated utterances.
Intervals describe test-source uncertainty conditional on the trained runs, not
uncertainty over all training randomness or all physical-mask settings.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_run(folder):
    files = sorted(folder.glob('predictions_*.npz'))
    if not files: raise ValueError(f'No predictions in {folder}')
    records = []
    ids,y = None,None
    for file in files:
        with np.load(file,allow_pickle=False) as data:
            if ids is None: ids,y = data['sample_id'].copy(),data['y'].copy()
            if not np.array_equal(ids,data['sample_id']) or not np.array_equal(y,data['y']):
                raise ValueError('Seed prediction alignment failure')
            records.append({key:np.abs(data[key]-y).astype(np.float64) for key in data.files if key not in ('sample_id','y')})
    return ids,y,{key:np.mean([record[key] for record in records],axis=0) for key in records[0]},len(records)


def interval(difference,ids,repetitions,seed):
    groups = np.asarray([str(value).rsplit('$_$',1)[0] for value in ids])
    sources = np.unique(groups)
    sums = np.array([difference[groups==source].sum() for source in sources])
    sizes = np.array([np.sum(groups==source) for source in sources])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(sources),size=(repetitions,len(sources)))
    samples = sums[indices].sum(axis=1)/sizes[indices].sum(axis=1)
    return dict(mae_difference=float(difference.mean()),ci95=list(map(float,np.quantile(samples,[.025,.975]))),source_videos=len(sources),clips=len(ids))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repetitions',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=42)
    args = parser.parse_args()
    runs,effects,comparisons = {},[],[]
    for folder in sorted((ROOT/'results').glob('mosi_spatial_*')):
        if not (folder/'spatial_summary.json').exists(): continue
        ids,y,errors,seeds = load_run(folder)
        runs[folder.name]=(ids,y,errors,seeds)
        for condition in ('lower_face','lower_rectangle','upper_face','missing_visual'):
            effect = interval(errors[condition]-errors['clean'],ids,args.repetitions,args.seed)
            effects.append(dict(run=folder.name,condition=condition,seeds=seeds,**effect))
    for name,(ids,y,errors,seeds) in runs.items():
        if not name.endswith('_augmented'): continue
        counterpart = name.removesuffix('_augmented')+'_clean'
        if counterpart not in runs: continue
        other_ids,other_y,other,_ = runs[counterpart]
        if not np.array_equal(ids,other_ids) or not np.array_equal(y,other_y): raise ValueError('Training variant alignment failure')
        for condition in ('clean','lower_face','lower_rectangle','upper_face','missing_visual'):
            effect = interval(errors[condition]-other[condition],ids,args.repetitions,args.seed)
            comparisons.append(dict(model=name.removesuffix('_augmented'),comparison='augmented minus clean training',condition=condition,**effect))
    report = dict(method='paired MAE, seed-averaged clip errors, source-video cluster bootstrap',config=vars(args),
                  convention='positive occlusion effect means masking hurts; negative augmentation effect means augmentation helps',
                  limitation='conditional on trained runs and synthetic overlays; no physical-mask or across-dataset generalization claim',
                  occlusion_effects=effects,augmentation_effects=comparisons)
    (ROOT/'results/robustness_analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for effect in effects:
        if effect['condition']=='lower_face': print(json.dumps(effect))
    for effect in comparisons:
        if effect['condition']=='lower_face': print(json.dumps(effect))


if __name__=='__main__': main()
