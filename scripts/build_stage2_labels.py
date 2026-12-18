"""Stage 2 — build canonical emotion label normalization artifacts.

Reads the raw annotations already verified in Stage 1 and writes:
  unified_multimodal_emotion/metadata/label_mapping.csv
  unified_multimodal_emotion/metadata/labeled_samples.csv
  unified_multimodal_emotion/metadata/ambiguous_samples.csv
  unified_multimodal_emotion/metadata/unlabeled_samples.csv
  unified_multimodal_emotion/reports/stage2_summary.json

No media is touched; no preprocessing is performed.
"""
import csv, json, os, pickle, collections
import numpy as np
import h5py

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'unified_multimodal_emotion')
MD = os.path.join(OUT, 'metadata')
RP = os.path.join(OUT, 'reports')
os.makedirs(MD, exist_ok=True); os.makedirs(RP, exist_ok=True)

CANON = [('neutral', 0), ('happy', 1), ('sad', 2), ('angry', 3), ('surprised', 4), ('disgusted', 5), ('fearful', 6)]
CANON_NAME = {i: n for n, i in CANON}
CANON_ID = {n: i for n, i in CANON}
PROJ = ROOT

# ---------------------------------------------------------------- label_mapping
mapping_rows = []
def map_row(dataset, orig, orig_id, canon, status, rule, notes=''):
    mapping_rows.append(dict(dataset=dataset, original_label=orig, original_label_id=orig_id,
                             canonical_label=canon,
                             canonical_label_id=(CANON_ID[canon] if canon else ''),
                             mapping_status=status, mapping_rule=rule, notes=notes))

# MELD: direct 1:1 mapping
MELD_VOCAB = ['neutral', 'joy', 'sadness', 'anger', 'surprise', 'fear', 'disgust']
MELD_MAP = {'neutral': 'neutral', 'joy': 'happy', 'sadness': 'sad', 'anger': 'angry',
            'surprise': 'surprised', 'fear': 'fearful', 'disgust': 'disgusted'}
for i, lab in enumerate(MELD_VOCAB):
    map_row('MELD', lab, i, MELD_MAP[lab], 'mapped_direct',
            'direct semantic equivalent (MELD 7-class -> canonical 7-class)', '')

# MOSEI: six intensity dimensions -> canonical class via documented policy
MOSEI_DIMS = ['happy', 'sad', 'anger', 'surprise', 'disgust', 'fear']
for i, lab in enumerate(MOSEI_DIMS):
    map_row('CMU-MOSEI', lab, i, {'happy': 'happy', 'sad': 'sad', 'anger': 'angry', 'surprise': 'surprised',
                                  'disgust': 'disgusted', 'fear': 'fearful'}[lab],
            'mapped_direct', 'emotion-intensity dimension -> canonical class (dominance policy, see notes)',
            'policy: exactly-one-positive -> that class; multi-positive -> dominant only if top>=2*second AND top>=1.0; else ambiguous_multi_emotion; all-zero -> unlabeled')
map_row('CMU-MOSEI', 'no_positive_emotion_score', '', '', 'unlabeled', 'all six intensity scores == 0', '')

# MOSI: sentiment only
for lab in ['Negative', 'Neutral', 'Positive']:
    map_row('CMU-MOSI', lab, ['Negative', 'Neutral', 'Positive'].index(lab), '', 'unlabeled',
            'sentiment class only; no categorical emotion annotation in release', 'sentiment preserved in metadata')

# MER2023 / MER2024: shared discrete vocabulary
MER_VOCAB = ['neutral', 'happy', 'sad', 'angry', 'worried', 'surprise']
MER_MAP = {'neutral': 'neutral', 'happy': 'happy', 'sad': 'sad', 'angry': 'angry',
           'surprise': 'surprised'}
for ds in ('MER2023', 'MER2024'):
    for i, lab in enumerate(MER_VOCAB):
        if lab in MER_MAP:
            map_row(ds, lab, i, MER_MAP[lab], 'mapped_direct',
                    'direct semantic equivalent (MER discrete vocabulary -> canonical 7-class)', '')
        else:
            map_row(ds, lab, i, '', 'unmappable_pending_approval',
                    'no exact canonical class for "worried"; proposal A keeps annotation unmapped',
                    'alternative proposal B: document as semantic approximation of fearful (needs approval)')

with open(os.path.join(MD, 'label_mapping.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['dataset', 'original_label', 'original_label_id', 'canonical_label',
                                      'canonical_label_id', 'mapping_status', 'mapping_rule', 'notes'])
    w.writeheader(); w.writerows(mapping_rows)

# ---------------------------------------------------------------- helpers
labeled, ambiguous, unlabeled = [], [], []
class_dist = collections.Counter()      # (dataset, split, canonical)
status_dist = collections.Counter()     # (dataset, status)

def add_labeled(ds, sid, split, orig_label, orig_id, canon, scores='', sentiment='',
                status='mapped_direct', source='', media_note=''):
    labeled.append(dict(dataset=ds, original_sample_id=sid, split=split, original_label=orig_label,
                        original_label_id=orig_id, canonical_label=canon,
                        canonical_label_id=(CANON_ID[canon] if canon else ''),
                        original_emotion_scores=scores, sentiment_score=sentiment,
                        mapping_status=status, annotation_source=source, media_note=media_note))
    status_dist[(ds, status)] += 1
    if canon:
        class_dist[(ds, split, canon)] += 0

def add_unlabeled(ds, sid, split, reason, source='', media_note=''):
    unlabeled.append(dict(dataset=ds, original_sample_id=sid, split=split, reason=reason,
                          annotation_source=source, media_note=media_note))
    status_dist[(ds, 'unlabeled')] += 1

# ---------------------------------------------------------------- CMU-MOSI
d = pickle.load(open(os.path.join(PROJ, 'data/raw/mosi/aligned_50.pkl'), 'rb'))
for split in ('train', 'valid', 'test'):
    sp = d[split]
    for i, sid in enumerate(sp['id']):
        add_unlabeled('CMU-MOSI', sid, split, 'no_categorical_emotion_annotation',
                      'MMSA aligned_50.pkl', f"sentiment={float(sp['regression_labels'][i]):.3f}; text available")

# ---------------------------------------------------------------- CMU-MOSEI
d = pickle.load(open(os.path.join(PROJ, 'data/raw/mosei/aligned_50.pkl'), 'rb'))
pkl = collections.defaultdict(list)
for split in ('train', 'valid', 'test'):
    sp = d[split]
    for i, sid in enumerate(sp['id']):
        vid, cid = sid.split('$_$')
        pkl[vid].append(dict(split=split, sid=sid, cid=int(cid),
                             sent=float(sp['regression_labels'][i]),
                             cls=str(sp['annotations'][i]), text=str(sp['raw_text'][i])))

f = h5py.File(os.path.join(PROJ, 'downloads/mosei_labels/data/CMU_MOSEI_Labels.csd'), 'r')
grp = f['All Labels']['data']
csd = {v: (grp[v]['features'][:], grp[v]['intervals'][:]) for v in grp.keys()}
f.close()

def lcs_align(pk_items, feats):
    """map pkl items (sorted by clip id) to csd rows (sorted by start) as subsequence on sentiment."""
    n, m = len(pk_items), len(feats)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if abs(pk_items[i-1]['sent'] - feats[j-1, 0]) < 1e-6:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    mapping = {}
    i, j = n, m
    while i > 0 and j > 0:
        if abs(pk_items[i-1]['sent'] - feats[j-1, 0]) < 1e-6 and dp[i][j] == dp[i-1][j-1] + 1:
            mapping[i-1] = j-1; i -= 1; j -= 1
        elif dp[i-1][j] >= dp[i][j-1]:
            i -= 1
        else:
            j -= 1
    return mapping

n_mosei_mapped = 0; n_mosei_mismatch = 0
mosei_csd_only = 0
for vid, items in pkl.items():
    items = sorted(items, key=lambda x: x['cid'])
    if vid not in csd:
        for it in items:
            add_unlabeled('CMU-MOSEI', it['sid'], it['split'], 'missing_label_row', 'CMU_MOSEI_Labels.csd', 'no CSD row for source video')
        continue
    feats, intervals = csd[vid]
    order = np.argsort(intervals[:, 0])
    fs = feats[order]
    if len(items) == len(fs):
        mapping = {i: i for i in range(len(items))}
    else:
        n_mosei_mismatch += 1
        mapping = lcs_align(items, fs)
    mosei_csd_only += len(fs) - len(mapping)
    for i, it in enumerate(items):
        j = mapping.get(i)
        if j is None:
            add_unlabeled('CMU-MOSEI', it['sid'], it['split'], 'label_alignment_failed', 'CMU_MOSEI_Labels.csd', 'no CSD row aligned')
            continue
        row = fs[j]
        sent = float(row[0]); scores = {'happy': float(row[1]), 'sad': float(row[2]), 'anger': float(row[3]),
                                        'surprise': float(row[4]), 'disgust': float(row[5]), 'fear': float(row[6])}
        pos = {k: v for k, v in scores.items() if v > 0}
        scores_json = json.dumps({k: round(v, 4) for k, v in scores.items()}, sort_keys=True)
        sent_j = round(sent, 6); sent_p = round(it['sent'], 6)
        if abs(sent_j - sent_p) > 1e-3:
            n_mosei_mismatch += 1
        n_mosei_mapped += 1
        if not pos:
            add_unlabeled('CMU-MOSEI', it['sid'], it['split'], 'all_emotion_scores_zero',
                          'CMU_MOSEI_Labels.csd', f'sentiment={sent:.3f}')
            continue
        if len(pos) == 1:
            lab = next(iter(pos))
            canon_lab = {'happy': 'happy', 'sad': 'sad', 'anger': 'angry', 'surprise': 'surprised',
                         'disgust': 'disgusted', 'fear': 'fearful'}[lab]
            add_labeled('CMU-MOSEI', it['sid'], it['split'], lab, MOSEI_DIMS.index(lab),
                        canon_lab,
                        scores_json, f'{sent:.3f}', 'mapped_direct', 'CMU_MOSEI_Labels.csd', '')
            class_dist[('CMU-MOSEI', it['split'], {'happy': 'happy', 'sad': 'sad', 'anger': 'angry',
                                                   'surprise': 'surprised', 'disgust': 'disgusted',
                                                   'fear': 'fearful'}[lab])] += 1
            continue
        ranked = sorted(pos.items(), key=lambda kv: -kv[1])
        top, second = ranked[0], ranked[1]
        if top[1] >= 2 * second[1] and top[1] >= 1.0:
            lab = top[0]
            canon_lab = {'happy': 'happy', 'sad': 'sad', 'anger': 'angry', 'surprise': 'surprised',
                         'disgust': 'disgusted', 'fear': 'fearful'}[lab]
            add_labeled('CMU-MOSEI', it['sid'], it['split'], lab, MOSEI_DIMS.index(lab),
                        canon_lab,
                        scores_json, f'{sent:.3f}', 'mapped_dominant_threshold',
                        'CMU_MOSEI_Labels.csd',
                        'dominant rule: top>=2*second and top>=1.0')
            class_dist[('CMU-MOSEI', it['split'], {'happy': 'happy', 'sad': 'sad', 'anger': 'angry',
                                                   'surprise': 'surprised', 'disgust': 'disgusted',
                                                   'fear': 'fearful'}[lab])] += 1
        else:
            ambiguous.append(dict(dataset='CMU-MOSEI', original_sample_id=it['sid'], split=it['split'],
                                  original_emotion_scores=scores_json,
                                  top1=f'{top[0]}={top[1]:.3f}', top2=f'{second[0]}={second[1]:.3f}',
                                  reason='multiple_positive_emotions_below_dominance_threshold'))
            status_dist[('CMU-MOSEI', 'ambiguous_multi_emotion')] += 1

# ---------------------------------------------------------------- MELD
MELD_SPLIT_FILE = {'train': 'train', 'dev': 'dev', 'test': 'test'}
meld_media_dir = {s: os.path.join(PROJ, 'data/raw/meld', s) for s in ('train', 'dev', 'test')}
meld_missing = 0
for split in ('train', 'dev', 'test'):
    path = os.path.join(PROJ, f'third_party/MELD/data/MELD/{split}_sent_emo.csv')
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    known = set()
    for r in rows:
        sid = f"dia{r['Dialogue_ID']}_utt{r['Utterance_ID']}"
        known.add(sid)
        fn = sid + '.mp4'
        exists = os.path.isfile(os.path.join(meld_media_dir[split], fn))
        if not exists:
            meld_missing += 1
        lab = r['Emotion']
        add_labeled('MELD', sid, split, lab, MELD_VOCAB.index(lab), MELD_MAP[lab],
                    '', r['Sentiment'], 'mapped_direct', f'{split}_sent_emo.csv',
                    '' if exists else 'media_missing')
        class_dist[('MELD', split, MELD_MAP[lab])] += 1
    # extras: media files without official metadata
    if os.path.isdir(meld_media_dir[split]):
        for fn in sorted(os.listdir(meld_media_dir[split])):
            if fn.endswith('.mp4') and os.path.splitext(fn)[0] not in known:
                add_unlabeled('MELD', os.path.splitext(fn)[0], split, 'media_without_official_metadata',
                              'MELD.Raw.tar.gz', 'extra file retained; no annotation row')

# ---------------------------------------------------------------- MER2023
mer23_label_files = {
    'train': os.path.join(PROJ, 'data/raw/mer2023/full/train-label.csv'),
    'test1': os.path.join(PROJ, 'data/raw/mer2023/testsets/labels/test1-label.csv'),
    'test2': os.path.join(PROJ, 'data/raw/mer2023/testsets/labels/test2-label.csv'),
    'test3': os.path.join(PROJ, 'data/raw/mer2023/testsets/labels/test3-label.csv'),
}
mer23_labeled_ids = set()
mer23_unmapped = 0
for split, path in mer23_label_files.items():
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    for r in rows:
        name = r['name']; mer23_labeled_ids.add(name)
        lab = r['discrete']; val = r.get('valence', '')
        if lab in MER_MAP:
            add_labeled('MER2023', name, split, lab, MER_VOCAB.index(lab), MER_MAP[lab],
                        f'valence={val}' if val not in ('', None) else '', val or '',
                        'mapped_direct', os.path.basename(path), '')
            class_dist[('MER2023', split, MER_MAP[lab])] += 1
        else:
            add_labeled('MER2023', name, split, lab, MER_VOCAB.index(lab), '', 
                        f'valence={val}' if val not in ('', None) else '', val or '',
                        'unmappable_pending_approval', os.path.basename(path), 'no canonical class for worried')
            mer23_unmapped += 1
# MER2023 test3 pool: media without labels (prefer authoritative archive listing if present)
test3_dir = os.path.join(PROJ, 'data/raw/mer2023/full/test3')
test3_list = os.path.join(PROJ, 'data/raw/mer2023/full/test3_media_list.txt')
if os.path.isfile(test3_list):
    media_names = [ln.strip() for ln in open(test3_list) if ln.strip()]
elif os.path.isdir(test3_dir):
    media_names = [fn for fn in os.listdir(test3_dir) if os.path.splitext(fn)[1].lower() in ('.mp4', '.avi')]
else:
    media_names = []
for fn in sorted(media_names):
    stem = os.path.splitext(os.path.basename(fn))[0]
    if stem not in mer23_labeled_ids:
        add_unlabeled('MER2023', stem, 'test3_pool', 'unlabeled_semi_supervised_pool',
                      'mer2023train archive (test3/)', 'media in archive')

# ---------------------------------------------------------------- MER2024
mer24_dir = os.path.join(PROJ, 'data/raw/mer2024/hf')
rows = list(csv.DictReader(open(os.path.join(mer24_dir, 'label-disdim.csv'), encoding='utf-8')))
for r in rows:
    lab = r['discrete']; val = r.get('valence', '')
    if lab in MER_MAP:
        add_labeled('MER2024', r['name'], 'labeled', lab, MER_VOCAB.index(lab), MER_MAP[lab],
                    f'valence={val}' if val not in ('', None) else 'valence=null', val or '',
                    'mapped_direct', 'label-disdim.csv', 'in video-labeled set')
        class_dist[('MER2024', 'labeled', MER_MAP[lab])] += 1
    else:
        add_labeled('MER2024', r['name'], 'labeled', lab, MER_VOCAB.index(lab), '',
                    f'valence={val}' if val not in ('', None) else 'valence=null', val or '',
                    'unmappable_pending_approval', 'label-disdim.csv', 'in video-labeled set')
# reference label sets for pool test partitions
for fname, split in (('reference-noise.csv', 'noise_test'), ('reference-semi.csv', 'semi_test')):
    path = os.path.join(mer24_dir, fname)
    for r in csv.DictReader(open(path, encoding='utf-8')):
        lab = r['discrete']
        if lab in MER_MAP:
            add_labeled('MER2024', r['name'], split, lab, MER_VOCAB.index(lab), MER_MAP[lab],
                        '', '', 'mapped_direct', fname, 'media in unlabeled pool archive (pending extraction)')
            class_dist[('MER2024', split, MER_MAP[lab])] += 1
        else:
            add_labeled('MER2024', r['name'], split, lab, MER_VOCAB.index(lab), '',
                        '', '', 'unmappable_pending_approval', fname, 'media in unlabeled pool archive (pending extraction)')
# MER2024 pool unlabeled ids from subtitle csv
pool_unlabeled = 0
pool_ids = set()
sub_path = os.path.join(PROJ, 'downloads/mer2024_unlabeled_subtitle.csv')
if os.path.isfile(sub_path):
    for r in csv.DictReader(open(sub_path, encoding='utf-8')):
        pool_ids.add(r['name'])
labeled_pool_ids = {x['original_sample_id'] for x in labeled if x['dataset'] == 'MER2024'}
for sid in sorted(pool_ids - labeled_pool_ids):
    add_unlabeled('MER2024', sid, 'unlabeled_pool', 'pool_sample_without_canonical_emotion_label',
                  'unlabeled-with-test2noise-subtitle.csv', 'media in pool archive (pending extraction)')
    pool_unlabeled += 1

# ---------------------------------------------------------------- write CSVs
def write_csv(name, rows, fields):
    with open(os.path.join(MD, name), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

write_csv('labeled_samples.csv', labeled, ['dataset', 'original_sample_id', 'split', 'original_label',
                                           'original_label_id', 'canonical_label', 'canonical_label_id',
                                           'original_emotion_scores', 'sentiment_score', 'mapping_status',
                                           'annotation_source', 'media_note'])
write_csv('ambiguous_samples.csv', ambiguous, ['dataset', 'original_sample_id', 'split',
                                               'original_emotion_scores', 'top1', 'top2', 'reason'])
write_csv('unlabeled_samples.csv', unlabeled, ['dataset', 'original_sample_id', 'split', 'reason',
                                               'annotation_source', 'media_note'])

# ---------------------------------------------------------------- summary
summary = {
    'generated_utc': __import__('time').strftime('%Y-%m-%dT%H:%M:%SZ', __import__('time').gmtime()),
    'counts': {},
    'class_distribution': {},
    'status_distribution': {},
    'mosei_alignment': dict(mapped=n_mosei_mapped, videos_with_csd_only_extra_rows=n_mosei_mismatch,
                            csd_rows_without_media=mosei_csd_only),
    'meld_missing_media_rows': meld_missing,
    'mer2023_unmapped_worried': mer23_unmapped,
}
for ds in ('CMU-MOSI', 'CMU-MOSEI', 'MELD', 'MER2023', 'MER2024'):
    lab = [r for r in labeled if r['dataset'] == ds]
    amb = [r for r in ambiguous if r['dataset'] == ds]
    unl = [r for r in unlabeled if r['dataset'] == ds]
    summary['counts'][ds] = dict(labeled_rows=len(lab), ambiguous_rows=len(amb), unlabeled_rows=len(unl),
                                 labeled_with_canonical=sum(1 for r in lab if r['canonical_label']),
                                 labeled_unmappable=sum(1 for r in lab if not r['canonical_label']))
num = max([CANON_ID[n] for n, _ in CANON] + [0]) + 1
for ds in ('CMU-MOSI', 'CMU-MOSEI', 'MELD', 'MER2023', 'MER2024'):
    summary['class_distribution'][ds] = {}
    for split in sorted({k[1] for k in class_dist if k[0] == ds}):
        row = {}
        for n, i in CANON:
            c = class_dist.get((ds, split, n), 0)
            if c: row[n] = c
        summary['class_distribution'][ds][split] = row
for k, v in sorted(status_dist.items()):
    summary['status_distribution'][f'{k[0]}|{k[1]}'] = v
with open(os.path.join(RP, 'stage2_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=1)[:12000])
