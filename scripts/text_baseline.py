"""Real full-split MELD TF-IDF baseline. Validation selects C; test is held out."""
import argparse
import json
from pathlib import Path
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def metrics(y, pred):
    return dict(accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average='macro'),
                weighted_f1=f1_score(y, pred, average='weighted'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['emotion', 'sentiment'], default='emotion')
    args = parser.parse_args()
    rows = [json.loads(line) for line in (ROOT / 'data/manifests/meld.jsonl').read_text().splitlines()]
    parts = {split: [r for r in rows if r['split'] == split] for split in ('train', 'dev', 'test')}
    x = {s: [r['text'] for r in group] for s, group in parts.items()}
    y = {s: [r[args.task] for r in group] for s, group in parts.items()}
    best, best_score, trials = None, -1, []
    started = time.time()
    for c in (0.1, 1.0, 10.0):
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True),
                              LogisticRegression(C=c, max_iter=1000, random_state=42))
        model.fit(x['train'], y['train'])
        score = metrics(y['dev'], model.predict(x['dev']))
        trials.append(dict(C=c, **score))
        if score['macro_f1'] > best_score:
            best, best_score, best_c = model, score['macro_f1'], c
    pred = best.predict(x['test'])
    dummy = DummyClassifier(strategy='most_frequent').fit(np.zeros((len(y['train']), 1)), y['train'])
    report = dict(dataset='MELD', task=args.task, model='TF-IDF + LogisticRegression',
                  protocol='official dialogue splits; train-only vocabulary; dev macro-F1 selects C',
                  scope='text-only reference, no masked-face claim', counts={s: len(v) for s, v in parts.items()},
                  seed=42, selected_C=best_c, validation_trials=trials, test=metrics(y['test'], pred),
                  majority_test=metrics(y['test'], dummy.predict(np.zeros((len(pred), 1)))),
                  classification_report=classification_report(y['test'], pred, output_dict=True, zero_division=0),
                  confusion_matrix=confusion_matrix(y['test'], pred).tolist(), labels=sorted(set(y['test'])),
                  elapsed_seconds=time.time()-started)
    dest = ROOT / f'results/meld_text_{args.task}.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + '\n')
    (ROOT / f'results/meld_text_{args.task}_predictions.jsonl').write_text(''.join(json.dumps(dict(sample_id=r['sample_id'], truth=t, prediction=p)) + '\n' for r, t, p in zip(parts['test'], y['test'], pred)))
    print(json.dumps({k: report[k] for k in ('task', 'counts', 'test', 'majority_test', 'elapsed_seconds')}, indent=2))


if __name__ == '__main__':
    main()
