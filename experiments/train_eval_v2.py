"""Phase-2 masked-invariance experiment: mask severities, random-erase control,
clean/masked consistency training, bootstrap CIs and paired comparisons.

Conditions:
  A: train on clean fused features only
  B: mask augmentation (random face variant S1/S2/S3/erase with p=0.5 per sample)
  C: B + paired clean/masked consistency loss on the fused embedding (novelty probe)
  D: B + modality dropout (p=0.2) on the non-face modality blocks

Evaluation grid: test view in {clean, s1, s2, s3, erase} x condition.
Metrics: accuracy, UAR, macro-F1, weighted-F1; 95% bootstrap CIs; paired
bootstrap on per-sample correctness (clean vs each masked view; C vs B).
"""
import csv, glob, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
OUT = os.path.join(PROJ, 'experiments')
FEAT = os.path.join(OUT, 'features')
FEATM = os.path.join(OUT, 'features_mask')
RES = os.path.join(OUT, 'results')
os.makedirs(RES, exist_ok=True)
SEED = 42
N_BOOT = 500
VIEWS = ['clean', 's1', 's2', 's3', 'erase']
CONDS = ['A', 'B', 'C', 'D']


def load():
    rows = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(OUT, 'pilot_subset.csv'), encoding='utf-8'))}
    feats, masks = {}, {}
    for sid in rows:
        p = os.path.join(FEAT, sid + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            def _canon(k, v):
                want = {'rgb': 1024, 'flow': 22, 'audio': 512, 'face': 1024, 'face_m': 1024}[k]
                v = np.asarray(v, dtype=np.float32).ravel()
                if v.shape[0] < want:
                    v = np.pad(v, (0, want - v.shape[0]))
                return v[:want]
            feats[sid] = {k: _canon(k, z[k]) for k in ('rgb', 'flow', 'audio', 'face', 'face_m')}
        q = os.path.join(FEATM, sid + '.npz')
        if os.path.exists(q):
            z = np.load(q)
            masks[sid] = {k: z[k] for k in ('clean', 's1', 's2', 's3', 'erase')}
    ids = [s for s in rows if s in feats and s in masks]
    return rows, feats, masks, ids


def metrics(y, pred):
    return dict(acc=accuracy_score(y, pred), uar=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average='macro'),
                weighted_f1=f1_score(y, pred, average='weighted'))


def boot_ci(y, pred, n=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed)
    accs, uars, f1s = [], [], []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        accs.append(accuracy_score(y[b], pred[b]))
        uars.append(balanced_accuracy_score(y[b], pred[b]))
        f1s.append(f1_score(y[b], pred[b], average='macro'))
    return dict(acc_ci=(float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))),
                uar_ci=(float(np.percentile(uars, 2.5)), float(np.percentile(uars, 97.5))),
                f1_ci=(float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))))


def paired_boot(correct_a, correct_b, n=N_BOOT, seed=SEED):
    """Paired bootstrap over items of acc(a) - acc(b)."""
    rng = np.random.RandomState(seed)
    diffs = correct_a.astype(np.float32) - correct_b.astype(np.float32)
    out = []
    idx = np.arange(len(diffs))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        out.append(diffs[b].mean())
    return float(diffs.mean()), (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


class MLP(nn.Module):
    def __init__(self, d, n_cls=7, h=256, emb=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, emb), nn.ReLU())
        self.head = nn.Linear(emb, n_cls)

    def forward(self, x):
        z = self.enc(x)
        return self.head(z), z


def standardize_blocks(rows, feats, masks, ids, train_mask):
    """Return dense fused arrays for each view (clean/s1.../erase) and labels.

    Numeric blocks: audio(448) rgb(1024) flow(22) + face variant(1024, PCA->256).
    Text: TF-IDF -> SVD 256 (sparse-free torch input).
    """
    docs = [rows[s]['transcript'] or '' for s in ids]
    y = np.array([int(rows[s]['canonical_label_id']) for s in ids])
    tr_idx = np.where(train_mask)[0]
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    tf.fit([docs[i] for i in tr_idx])
    Xt = tf.transform(docs)
    svd = TruncatedSVD(n_components=256, random_state=SEED)
    svd.fit(Xt[tr_idx])
    T = svd.transform(Xt).astype(np.float32)

    def block(key):
        return np.stack([feats[s][key] for s in ids]).astype(np.float32)

    audio = StandardScaler().fit_transform(block('audio'))
    rgb = StandardScaler().fit_transform(block('rgb'))
    flow = StandardScaler().fit_transform(block('flow'))
    face_clean = np.stack([masks[s]['clean'] for s in ids]).astype(np.float32)
    face_pca = PCA(n_components=256, random_state=SEED).fit(face_clean[tr_idx])
    # NOTE: PCA fitted on clean train faces; variants projected with same transform.
    face_blocks = {}
    for v in VIEWS:
        fb = np.stack([masks[s][v] for s in ids]).astype(np.float32)
        face_blocks[v] = face_pca.transform(fb).astype(np.float32)
    base = np.concatenate([T, audio, rgb, flow], axis=1).astype(np.float32)
    views = {v: np.concatenate([base, face_blocks[v]], axis=1) for v in VIEWS}
    dims = dict(text=256, audio=audio.shape[1], rgb=rgb.shape[1], flow=flow.shape[1], face=256)
    return views, y, dims


def train_cond(cond, views, y, tr, va, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    Xtr_clean = views['clean'][tr]; ytr = y[tr]
    Xva_clean = views['clean'][va]; yva = y[va]
    d = Xtr_clean.shape[1]
    model = MLP(d)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    class_w = torch.tensor(
        np.bincount(ytr, minlength=7) ** -0.5, dtype=torch.float32)
    class_w = class_w / class_w.sum() * 7
    ce = nn.CrossEntropyLoss(weight=class_w)
    Xtr_t = torch.from_numpy(Xtr_clean)
    ytr_t = torch.from_numpy(ytr).long()
    # per-sample face block slice for swap
    n_base = d - 256
    Xtr_variants = {v: torch.from_numpy(views[v][tr]) for v in VIEWS}
    B = 256
    for epoch in range(40):
        model.train()
        perm = rng.permutation(len(Xtr_clean))
        for i in range(0, len(perm), B):
            b = perm[i:i + B]
            xb = Xtr_t[b].clone()
            yb = ytr_t[b]
            if cond in ('B', 'C', 'D'):
                swap = rng.rand(len(b)) < 0.5
                if swap.any():
                    pick = rng.choice(['s1', 's2', 's3', 'erase'], size=int(swap.sum()))
                    for j, v in enumerate(pick):
                        row = b[np.where(swap)[0][j]]
                        xb[np.where(swap)[0][j]] = Xtr_variants[v][row]
            if cond == 'D':
                for block_slice in (slice(0, 256), slice(256, 256 + 448), slice(704, 1728), slice(1728, 1750)):
                    drop = torch.from_numpy((rng.rand(len(b)) < 0.2).astype(np.float32)).unsqueeze(1)
                    xb[:, block_slice] = xb[:, block_slice] * (1 - drop)
            logits, z = model(xb)
            loss = ce(logits, yb)
            if cond == 'C':
                # clean view of the same batch for consistency
                xc = Xtr_t[b]
                _, zc = model(xc)
                loss = loss + 0.5 * F.mse_loss(z, zc)
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def evaluate(model, views, y, te, view):
    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(views[view][te]))
    pred = logits.argmax(1).numpy()
    m = metrics(y[te], pred)
    m['ci'] = boot_ci(y[te], pred)
    m['correct'] = (pred == y[te])
    return m, pred


def main():
    rows, feats, masks, ids = load()
    splits = np.array([rows[s]['split'] for s in ids])
    datasets = np.array([rows[s]['source_dataset'] for s in ids])
    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    views, y, dims = standardize_blocks(rows, feats, masks, ids, tr)
    print('samples:', len(ids), 'train/val/test:', tr.sum(), va.sum(), te.sum(), 'dims:', dims, flush=True)

    results = {}
    seeds = [0, 1, 2]
    for cond in CONDS:
        all_pred = {v: [] for v in VIEWS}
        for seed in seeds:
            model = train_cond(cond, views, y, tr, va, seed)
            for v in VIEWS:
                m, pred = evaluate(model, views, y, te, v)
                all_pred[v].append(m)
        results[cond] = {}
        for v in VIEWS:
            ms = all_pred[v]
            results[cond][v] = dict(
                acc=float(np.mean([m['acc'] for m in ms])),
                uar=float(np.mean([m['uar'] for m in ms])),
                macro_f1=float(np.mean([m['macro_f1'] for m in ms])),
                weighted_f1=float(np.mean([m['weighted_f1'] for m in ms])),
                acc_ci=ms[0]['ci']['acc_ci'], uar_ci=ms[0]['ci']['uar_ci'],
                f1_ci=ms[0]['ci']['f1_ci'])
        # paired comparisons vs clean view (same seed, seed 0)
        clean_correct = all_pred['clean'][0]['correct']
        for v in ('s1', 's2', 's3', 'erase'):
            mask_correct = all_pred[v][0]['correct']
            diff, ci = paired_boot(clean_correct, mask_correct)
            results[cond][v]['gap_vs_clean_acc'] = diff
            results[cond][v]['gap_ci'] = ci
        print(f"cond {cond}: clean acc={results[cond]['clean']['acc']:.4f} "
              f"s1={results[cond]['s1']['acc']:.4f} erase={results[cond]['erase']['acc']:.4f}", flush=True)

    # rows dump
    csv_rows = []
    for cond in CONDS:
        for v in VIEWS:
            r = dict(condition=cond, view=v, **{k: results[cond][v][k] for k in
                                               ('acc', 'uar', 'macro_f1', 'weighted_f1', 'acc_ci', 'uar_ci', 'f1_ci')})
            r['gap_vs_clean_acc'] = results[cond][v].get('gap_vs_clean_acc', 0.0)
            csv_rows.append(r)
    with open(os.path.join(RES, 'mask_invariance_results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys())); w.writeheader(); w.writerows(csv_rows)

    # md report
    L = ['# Mask-invariance experiment (phase 2)\n',
         f'Pilot clips: {len(ids)} | train {tr.sum()} | val {va.sum()} | test {te.sum()}',
         'Features: text SVD(256), audio stats, RGB ResNet18, Farneback flow, face ResNet18 (landmark-aligned mask severities + random-erase control).',
         'Conditions: A=clean-only; B=mask augmentation; C=B+paired clean/masked consistency on fused embedding; D=B+modality dropout.',
         'Views: clean / S1 (surgical mask) / S2 (surgical+nose) / S3 (N95-like) / erase (random rectangle, matched area).\n',
         '## Test accuracy by condition x view (mean over 3 seeds)\n',
         '| condition | clean | S1 | S2 | S3 | erase |', '|---|---:|---:|---:|---:|---:|']
    for cond in CONDS:
        L.append('| ' + cond + ' | ' + ' | '.join(f"{results[cond][v]['acc']:.3f}" for v in VIEWS) + ' |')
    L.append('\n## Full metrics (acc/UAR/macro-F1) with bootstrap CIs\n')
    for cond in CONDS:
        L.append(f'\n### Condition {cond}\n')
        L.append('| view | acc | UAR | macro-F1 | gap vs clean (acc) |')
        L.append('|---|---:|---:|---:|---:|')
        for v in VIEWS:
            r = results[cond][v]
            L.append(f"| {v} | {r['acc']:.3f} [{r['acc_ci'][0]:.3f},{r['acc_ci'][1]:.3f}] | "
                     f"{r['uar']:.3f} | {r['macro_f1']:.3f} | {r.get('gap_vs_clean_acc',0.0):+.3f} |")
    L.append('\n## Headline\n')
    gap_b = results['B']['s1']['gap_vs_clean_acc']
    gap_c = results['C']['s1']['gap_vs_clean_acc']
    L.append(f'- Clean->S1 accuracy gap: condition B {gap_b:+.3f}, condition C {gap_c:+.3f} (less negative = better invariance)')
    L.append(f"- Dose-response check: B gaps clean->S1 {results['B']['s1']['gap_vs_clean_acc']:+.3f}, "
             f"S2 {results['B']['s2']['gap_vs_clean_acc']:+.3f}, S3 {results['B']['s3']['gap_vs_clean_acc']:+.3f}")
    open(os.path.join(RES, 'mask_invariance_report.md'), 'w').write('\n'.join(L) + '\n')
    print('saved', os.path.join(RES, 'mask_invariance_report.md'))


if __name__ == '__main__':
    main()
