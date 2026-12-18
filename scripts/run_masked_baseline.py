"""Real paired raw-video baseline using frozen features and train-only transforms.

Compare T, A, V, AT, AVT and visual augmentation. Validation selects ridge alpha.
This is an engineering pilot, not a published architecture reproduction.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_feature_baselines import metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'results/mosi_masked_pilot.json')
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    args = parser.parse_args()
    started = time.time()
    rows = [json.loads(line) for line in args.features.with_suffix('.jsonl').read_text().splitlines()]
    data = np.load(args.features,allow_pickle=False)
    ids = data['sample_id']
    if list(ids)!=[row['sample_id'] for row in rows]: raise ValueError('Feature/label ID mismatch')
    split = data['split']
    train,valid,test = split=='train',np.isin(split,['valid','dev']),split=='test'
    if min(train.sum(),valid.sum(),test.sum())<2: raise ValueError('Need all three splits')
    y = np.asarray([r['sentiment'] for r in rows])
    # No selection by labels or face-detector success. Log availability separately.
    texts = [r['text'] for r in rows]
    vectorizer = TfidfVectorizer(ngram_range=(1,2),max_features=10000,min_df=1,sublinear_tf=True)
    vectorizer.fit([texts[i] for i in np.flatnonzero(train)])
    text_sparse = vectorizer.transform(texts)
    n_components = min(64,train.sum()-1,text_sparse.shape[1]-1)
    svd = TruncatedSVD(n_components=n_components,random_state=42)
    svd.fit(text_sparse[train])
    text = svd.transform(text_sparse).astype(np.float32)
    text_scale = StandardScaler().fit(text[train])
    text = text_scale.transform(text)
    audio_scale = StandardScaler().fit(data['audio'][train])
    audio = np.clip(audio_scale.transform(data['audio']),-10,10)
    vision_scale = StandardScaler().fit(data['clean'][train])
    conditions = ['clean','lower_face','lower_rectangle','upper_face','missing_visual']
    visual = {c:np.clip(vision_scale.transform(data[c]),-10,10) for c in conditions}
    # Set true missing input to normalized zero, not the transform of a zero raw vector.
    visual['missing_visual'] = np.zeros_like(visual['clean'])
    for c in visual: visual[c][~data['visual_present']] = 0
    audio[~data['audio_present']] = 0
    def assemble(modalities,condition):
        return np.concatenate([{'T':text,'A':audio,'V':visual[condition]}[m] for m in modalities],axis=1)
    reports = []
    for modalities in ('T','A','V','AT','AVT'):
        variants = ['clean','augmented'] if 'V' in modalities else ['clean']
        for variant in variants:
            for seed in args.seeds:
                x = assemble(modalities,'clean')
                xtrain,ytrain = x[train],y[train]
                if variant=='augmented':
                    # Same training utterances under every controlled visual occlusion.
                    xtrain = np.concatenate([assemble(modalities,c)[train] for c in conditions])
                    ytrain = np.tile(y[train],len(conditions))
                best_score,best,best_alpha = float('inf'),None,None
                for alpha in (.1,1.,10.,100.):
                    model = Ridge(alpha=alpha,solver='lsqr',random_state=seed).fit(xtrain,ytrain)
                    # Select on clean validation; never tune on masked test outcomes.
                    score = float(np.abs(model.predict(x[valid])-y[valid]).mean())
                    if score<best_score: best_score,best,best_alpha = score,model,alpha
                result = dict(modalities=modalities,training=variant,seed=seed,alpha=best_alpha,
                              validation_mae=best_score,conditions={})
                pred_file = args.output.with_name(f'{args.output.stem}_{modalities}_{variant}_{seed}_predictions.npz')
                predictions = {}
                for condition in conditions:
                    pred = best.predict(assemble(modalities,condition)[test])
                    result['conditions'][condition] = metrics(y[test],pred)
                    predictions[condition] = pred
                for condition in conditions[1:]:
                    result['conditions'][condition]['mae_increase_from_clean'] = result['conditions'][condition]['mae']-result['conditions']['clean']['mae']
                args.output.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(pred_file,sample_id=ids[test],y=y[test],**predictions)
                reports.append(result)
                print(json.dumps(result),flush=True)
    report = dict(scope='paired raw-video synthetic-occlusion pilot; no paper-score reproduction',
                  feature_file=str(args.features),feature_metadata=json.loads(args.features.with_suffix('.meta.json').read_text()),
                  counts=dict(train=int(train.sum()),valid=int(valid.sum()),test=int(test.sum())),
                  features='TF-IDF+64D SVD; MFCC mean/std; frozen ImageNet ResNet18',
                  seeds_note='ridge is deterministic; repeated seeds are consistency checks, not independent stochastic training runs',
                  mean_face_detection_coverage=float(data['detection_coverage'].mean()),
                  unavailable_visual=int((~data['visual_present']).sum()),unavailable_audio=int((~data['audio_present']).sum()),
                  elapsed_seconds=time.time()-started,runs=reports)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__': main()
