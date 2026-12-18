"""Run unchanged upstream LMF/TFN modules with a project training harness.

This is an adapted baseline, NOT an exact reproduction of published scores.
Official MMSA features retain full sequences for text; LMF/TFN pool audio/vision.
MulT retains all three feature sequences.
Missing-visual evaluation is a feature ablation, not a face-mask experiment.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def upstream_model(name, dims):
    """Load only needed upstream modules, avoiding unrelated BERT dependencies."""
    if name=='MER_ATTENTION':
        sys.path.insert(0,str(ROOT/'src'))
        from masked_mer.mer_attention import MERAttentionRegression
        return MERAttentionRegression(dims)
    base = ROOT / 'third_party/MMSA/src/MMSA/models'
    for pkg in ('upstream', 'upstream.models', 'upstream.models.singleTask'):
        module = types.ModuleType(pkg)
        module.__path__ = []
        sys.modules[pkg] = module
    features = load_module('upstream.models.subNets', base / 'subNets/FeatureNets.py')
    features.__path__ = [str(base / 'subNets')]
    # MULT imports this symbol but never calls it with use_bert=False: cached BERT
    # embeddings are the actual inputs. No replacement encoder is executed.
    features.BertTextEncoder = None
    cls = getattr(load_module(f'upstream.models.singleTask.{name}', base / f'singleTask/{name}.py'), name)
    args = SimpleNamespace(feature_dims=dims, hidden_dims=(32, 16, 16), num_classes=1,
                           train_mode='regression', rank=4, dropouts=(.2, .2, .2, .2),
                           text_out=16, post_fusion_dim=32, use_bert=False,
                           dst_feature_dim_nheads=(16,2),nlevels=1,
                           attn_dropout=.1,attn_dropout_a=.1,attn_dropout_v=.1,
                           relu_dropout=.1,embed_dropout=.1,res_dropout=.1,
                           output_dropout=.2,text_dropout=.1,attn_mask=False,
                           conv1d_kernel_size_l=1,conv1d_kernel_size_a=1,conv1d_kernel_size_v=1)
    return cls(args)


def metrics(y, pred):
    nonzero = y != 0
    corr = float(np.corrcoef(y, pred)[0, 1]) if np.ptp(pred) > 1e-8 and np.ptp(y) > 1e-8 else None
    if corr is not None and not np.isfinite(corr): corr = None
    def accuracy(a,b): return float(np.mean(a==b))
    def weighted_f1(a,b):
        score = 0.
        for label in (False,True):
            tp = np.sum((a==label)&(b==label))
            fp = np.sum((a!=label)&(b==label))
            fn = np.sum((a==label)&(b!=label))
            denom = 2*tp+fp+fn
            score += (np.sum(a==label)/len(a))*(2*tp/denom if denom else 0.)
        return float(score)
    return dict(mae=float(np.mean(np.abs(y-pred))), pearson=corr,
                acc7=accuracy(np.rint(np.clip(y,-3,3)), np.rint(np.clip(pred,-3,3))),
                acc2_nonnegative=accuracy(y >= 0, pred >= 0),
                weighted_f1_nonnegative=weighted_f1(y >= 0, pred >= 0),
                acc2_exclude_zero=accuracy(y[nonzero] > 0, pred[nonzero] > 0),
                weighted_f1_exclude_zero=weighted_f1(y[nonzero] > 0, pred[nonzero] > 0))


def prepare(data,pool_av=True):
    arrays, stats = {}, {}
    for modality in ('text', 'audio', 'vision'):
        for split in ('train', 'valid', 'test'):
            values = np.asarray(data[split][modality], dtype=np.float32)
            values = np.nan_to_num(values, nan=0., posinf=0., neginf=0.)
            # Exclude zero-padded frames from both mean pooling and normalization.
            present = np.any(values != 0, axis=-1)
            if modality != 'text' and pool_av:
                values = (values * present[...,None]).sum(1) / np.maximum(present.sum(1, keepdims=True), 1)
                values = values[:,None,:]
            if split == 'train':
                valid = values[np.any(values != 0, axis=-1)]
                stats[modality] = (valid.mean(0), np.maximum(valid.std(0), 1e-6))
            mean, std = stats[modality]
            valid = np.any(values != 0, axis=-1, keepdims=True)
            values = np.clip((values-mean)/std, -10, 10) * valid
            arrays.setdefault(split, {})[modality] = torch.from_numpy(values.astype(np.float32))
    for split in arrays:
        arrays[split]['y'] = torch.tensor(np.asarray(data[split]['regression_labels'], dtype=np.float32).reshape(-1,1))
    return arrays


def evaluate(model, part, condition='clean'):
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(part['y']), 128):
            t, a, v = [part[key][start:start+128] for key in ('text', 'audio', 'vision')]
            if condition == 'missing_visual': v = torch.zeros_like(v)
            if condition == 'missing_audio': a = torch.zeros_like(a)
            preds.append(model(t,a,v)['M'].flatten().numpy())
    return np.concatenate(preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mosi', 'mosei'], default='mosi')
    parser.add_argument('--model', choices=['LMF', 'TFN', 'MULT'], default='LMF')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--modality-dropout', type=float, default=0.0)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    file = ROOT / f'data/raw/{args.dataset}/aligned_50.pkl'
    assets = json.loads((ROOT / 'configs/datasets.json').read_text())
    digest = hashlib.file_digest(file.open('rb'), 'sha256').hexdigest()
    if digest != assets[args.dataset + '_features']['sha256']:
        raise RuntimeError('Refusing to unpickle feature file without official SHA-256 match')
    with file.open('rb') as stream:
        data = pickle.load(stream)
    arrays = prepare(data,pool_av=args.model!='MULT')
    dims = tuple(arrays['train'][key].shape[-1] for key in ('text','audio','vision'))
    variant = 'dropout' if args.modality_dropout else 'clean'
    run_dir = ROOT / f'results/{args.dataset}_{args.model.lower()}_{variant}'
    run_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in args.seeds:
        started = time.time()
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = upstream_model(args.model, dims)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_mae, wait, history, best = float('inf'), 0, [], None
        for epoch in range(args.epochs):
            model.train()
            order = torch.randperm(len(arrays['train']['y']))
            losses = []
            for batch in order.split(32):
                if len(batch) < 2: continue  # upstream BatchNorm requires >=2
                t,a,v = [arrays['train'][key][batch].clone() for key in ('text','audio','vision')]
                if args.modality_dropout:
                    # Audio/visual dropout; keep lexical signal as a controlled reference.
                    for value in (a,v):
                        keep = (torch.rand(len(batch),1,1) >= args.modality_dropout).float()
                        value.mul_(keep)
                optimizer.zero_grad()
                loss = nn.functional.l1_loss(model(t,a,v)['M'], arrays['train']['y'][batch])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append(float(loss.detach()))
            pred = evaluate(model, arrays['valid'])
            val_mae = float(np.mean(np.abs(pred-arrays['valid']['y'].numpy().flatten())))
            history.append(dict(epoch=epoch+1, train_mae=float(np.mean(losses)), valid_mae=val_mae))
            if val_mae < best_mae:
                best_mae, best, best_epoch, wait = val_mae, copy.deepcopy(model.state_dict()), epoch+1, 0
            else: wait += 1
            if wait >= args.patience: break
        model.load_state_dict(best)
        torch.save(dict(state_dict=best, args=vars(args), dims=dims, best_epoch=best_epoch), run_dir / f'seed_{seed}.pt')
        test_y = arrays['test']['y'].numpy().flatten()
        conditions, predictions = {}, {}
        for condition in ('clean','missing_visual','missing_audio'):
            pred = evaluate(model, arrays['test'], condition)
            conditions[condition] = metrics(test_y,pred)
            predictions[condition] = pred
        np.savez_compressed(run_dir / f'predictions_{seed}.npz', ids=np.asarray(data['test']['id'],dtype=str), y=test_y, **predictions)
        report = dict(seed=seed, best_epoch=best_epoch, best_validation_mae=best_mae,
                      elapsed_seconds=time.time()-started, conditions=conditions, history=history)
        reports.append(report)
        (run_dir / f'seed_{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(seed=seed, best_epoch=best_epoch, seconds=report['elapsed_seconds'], test=conditions)),flush=True)
    summary = dict(dataset=args.dataset, model=args.model, upstream_commit=subprocess.check_output(['git','-C',str(ROOT/'third_party/MMSA'),'rev-parse','HEAD'],text=True).strip(),
                   feature_sha256=digest, config=vars(args), feature_dims=dims,
                   counts={s:len(p['y']) for s,p in arrays.items()},
                   scope='adapted upstream architecture; compact hyperparameters; not paper reproduction; missing visual is not a face mask',
                   runs=reports, aggregate={})
    for condition in ('clean','missing_visual','missing_audio'):
        summary['aggregate'][condition] = {key: dict(mean=float(np.mean([r['conditions'][condition][key] for r in reports])), std=float(np.std([r['conditions'][condition][key] for r in reports])))
                                           for key in reports[0]['conditions'][condition] if all(r['conditions'][condition][key] is not None for r in reports)}
    (run_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__': main()
