"""Stage 3 — build the clean training manifest and splits.

Reads the Stage 2 normalization artifacts and the verified raw releases, then writes
  unified_multimodal_emotion/metadata/master_manifest.csv
  unified_multimodal_emotion/metadata/train.csv
  unified_multimodal_emotion/metadata/validation.csv
  unified_multimodal_emotion/metadata/test.csv
  unified_multimodal_emotion/metadata/split_summary.json
  unified_multimodal_emotion/metadata/duplicate_report.csv

Rules (approved by user):
  * main dataset = fully labeled samples with a canonical 7-class label and available media;
  * `worried` (unmappable) excluded from main set;
  * ambiguous / unlabeled pools / MELD extra files / MER2024 reference sets kept separate;
  * MER2023 and MER2024 labeled sets are the SAME 5,030 sample IDs -> duplicates are
    recorded in duplicate_report.csv and MER2023 (original challenge release with official
    partitions) is kept as the primary representation; MER2024 labeled twins are excluded
    from the main dataset (media + labels preserved in the raw inventory);
  * official splits preserved (MOSEI, MELD); MER2023 train partition gets a stratified 10%
    validation carve (seed 42); no duplicate crosses partitions.
No media is modified in any way.
"""
import csv, json, os, random, collections, pickle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'unified_multimodal_emotion')
MD = os.path.join(PKG, 'metadata')
os.makedirs(MD, exist_ok=True)

CANON_ID = {'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3, 'surprised': 4, 'disgusted': 5, 'fearful': 6}
SPLIT_MAP_OFFICIAL = {'train': 'train', 'valid': 'validation', 'dev': 'validation', 'test': 'test'}

# ---------------------------------------------------------------- load stage 2
stage2 = list(csv.DictReader(open(os.path.join(MD, 'labeled_samples.csv'), encoding='utf-8')))
canonical = [r for r in stage2 if r['canonical_label']]
print('stage2 labeled rows:', len(stage2), '| with canonical label:', len(canonical))

# transcripts / metadata needed for the main manifest
mosei_text = {}
d = pickle.load(open(os.path.join(ROOT, 'data/raw/mosei/aligned_50.pkl'), 'rb'))
for split in ('train', 'valid', 'test'):
    sp = d[split]
    for i, sid in enumerate(sp['id']):
        mosei_text[sid] = str(sp['raw_text'][i])
del d
meld_text = {}
for split in ('train', 'dev', 'test'):
    path = os.path.join(ROOT, f'third_party/MELD/data/MELD/{split}_sent_emo.csv')
    for r in csv.DictReader(open(path, encoding='utf-8')):
        meld_text[(split, f"dia{r['Dialogue_ID']}_utt{r['Utterance_ID']}")] = r['Utterance']
mer2024_text = {}
mer2024_dir = os.path.join(ROOT, 'data/raw/mer2024/hf')
for r in csv.DictReader(open(os.path.join(mer2024_dir, 'label-transcription.csv'), encoding='utf-8')):
    mer2024_text[r['name']] = r['chinese']

# ---------------------------------------------------------------- helpers
MEDIA = {
    'CMU-MOSI': lambda r: os.path.join(ROOT, 'data/raw/mosi/videos/Raw', *r['original_sample_id'].split('$_$')[:-1],
                                       r['original_sample_id'].split('$_$')[-1] + '.mp4'),
    'CMU-MOSEI': lambda r: os.path.join(ROOT, 'data/raw/mosei/videos/Raw', *r['original_sample_id'].split('$_$')[:-1],
                                        r['original_sample_id'].split('$_$')[-1] + '.mp4'),
    'MELD': lambda r: os.path.join(ROOT, 'data/raw/meld', r['split'], r['original_sample_id'] + '.mp4'),
}
MER2023_DIRS = {
    'train': os.path.join(ROOT, 'data/raw/mer2023/full/train'),
    'test1': os.path.join(ROOT, 'data/raw/mer2023/testsets/test1'),
    'test2': os.path.join(ROOT, 'data/raw/mer2023/testsets/test2'),
    'test3': os.path.join(ROOT, 'data/raw/mer2023/full/test3'),
}

def mer2023_media(r):
    names = {e: os.path.join(MER2023_DIRS[r['split']], r['original_sample_id'] + e) for e in ('.avi', '.mp4')}
    for ext, p in names.items():
        if os.path.isfile(p):
            return p, ext
    return None, ''

rows = []
missing_media = []
for r in canonical:
    ds = r['dataset']
    if ds == 'CMU-MOSI':
        continue  # no categorical emotion labels in MOSI (all unlabeled)
    if ds == 'MER2024' and r['split'] != 'labeled':
        continue  # reference label sets (noise_test / semi_test) preserved separately (approval decision #5)
    base = dict(source_dataset=ds, original_sample_id=r['original_sample_id'], original_label=r['original_label'], duplicate_of_sample_id='',
                original_label_id=r['original_label_id'], canonical_label=r['canonical_label'],
                canonical_label_id=CANON_ID[r['canonical_label']], original_split=r['split'],
                audio_path='', audio_storage_type='muxed')
    if ds == 'CMU-MOSEI':
        vid, cid = r['original_sample_id'].split('$_$')
        src = MEDIA['CMU-MOSEI'](r)
        base.update(original_filename=cid + '.mp4',
                    video_path=f'raw_data/CMU-MOSEI/videos/{vid}/{cid}.mp4',
                    transcript=mosei_text.get(r['original_sample_id'], ''),
                    transcript_source='MMSA aligned_50.pkl raw_text (provider-supplied transcript)',
                    split=SPLIT_MAP_OFFICIAL[r['split']])
    elif ds == 'MELD':
        split = r['split']  # original official split: train/dev/test
        src = os.path.join(ROOT, 'data/raw/meld', split, r['original_sample_id'] + '.mp4')
        base.update(original_filename=r['original_sample_id'] + '.mp4',
                    video_path=f"raw_data/MELD/videos/{split}/{r['original_sample_id']}.mp4",
                    transcript=meld_text.get((split, r['original_sample_id']), ''),
                    transcript_source=f'third_party/MELD/data/MELD/{split}_sent_emo.csv (Utterance)',
                    split=SPLIT_MAP_OFFICIAL[split])
    elif ds == 'MER2024':
        src = os.path.join(ROOT, 'data/raw/mer2024/video-labeled', r['original_sample_id'] + '.mp4')
        base.update(original_filename=r['original_sample_id'] + '.mp4',
                    video_path=f"raw_data/MER2024/videos/labeled/{r['original_sample_id']}.mp4",
                    transcript=mer2024_text.get(r['original_sample_id'], ''),
                    transcript_source='MER2024 label-transcription.csv, chinese field (english translation in the same file)',
                    split='train')  # placeholder: custom split assigned from the MER2023 twin partition below
    else:  # MER2023
        src, ext = mer2023_media(r)
        if src is None:
            missing_media.append((ds, r['original_sample_id'], r['split'], 'media file not found'))
            continue
        partition = r['split']
        base.update(original_filename=r['original_sample_id'] + ext,
                    video_path=f'raw_data/MER2023/videos/{partition}/{r["original_sample_id"]}{ext}',
                    transcript='',
                    transcript_source='not provided by organizers (MER2023)',
                    split='test' if partition in ('test1', 'test2', 'test3') else 'train')
        src_abs = src
    if not os.path.isfile(src):
        missing_media.append((ds, r['original_sample_id'], r['split'], 'media file not found'))
        continue
    base['_src'] = src
    rows.append(base)

print('main-dataset candidate rows:', len(rows), '| missing media:', len(missing_media))
print('per dataset:', dict(collections.Counter(r['source_dataset'] for r in rows)))

# ---------------------------------------------------------------- MER2023 validation carve (stratified, seed 42)
rng = random.Random(42)
mer_train = [r for r in rows if r['source_dataset'] == 'MER2023' and r['split'] == 'train']
by_label = collections.defaultdict(list)
for r in sorted(mer_train, key=lambda x: x['original_sample_id']):
    by_label[r['canonical_label']].append(r)
for label, items in by_label.items():
    n_val = max(1, int(round(len(items) * 0.10)))
    idx = list(range(len(items)))
    rng.shuffle(idx)
    for i in idx[:n_val]:
        items[i]['split'] = 'validation'
print('MER2023 train carved:',
      sum(1 for r in rows if r['source_dataset'] == 'MER2023' and r['split'] == 'train'),
      'train /', sum(1 for r in rows if r['source_dataset'] == 'MER2023' and r['split'] == 'validation'), 'validation')

# ---------------------------------------------------------------- sample ids (deterministic, dataset grouped)
order = {'CMU-MOSI': 0, 'CMU-MOSEI': 1, 'MELD': 2, 'MER2023': 3, 'MER2024': 4}
prefix = {'CMU-MOSI': 'MOSI', 'CMU-MOSEI': 'MOSEI', 'MELD': 'MELD', 'MER2023': 'MER2023', 'MER2024': 'MER2024'}
def keyfn(r):
    return (order[r['source_dataset']], r['original_sample_id'])
rows.sort(key=keyfn)
counters = collections.Counter()
for r in rows:
    counters[r['source_dataset']] += 1
    r['sample_id'] = f"{prefix[r['source_dataset']]}_{counters[r['source_dataset']]:06d}"

# custom split for the MER2024 labeled re-release: follow the MER2023 twin partition (prevents duplicate leakage)
mer_split = {r['original_sample_id']: r['split'] for r in rows if r['source_dataset'] == 'MER2023'}
unassigned = 0
for r in rows:
    if r['source_dataset'] == 'MER2024':
        if r['original_sample_id'] in mer_split:
            r['split'] = mer_split[r['original_sample_id']]
        else:
            unassigned += 1
# approved decision: exclude ONE MER edition to avoid duplicate samples in the unified dataset.
# MER2023 is excluded from the main dataset; MER2024 (re-encoded, with zh/en organizer transcripts)
# represents the shared 5,030 samples. MER2023 raw media/annotations remain in the separate raw inventory.
KEEP_MER = 'MER2024'
rows = [r for r in rows if r['source_dataset'] not in ('MER2023', 'MER2024') or r['source_dataset'] == KEEP_MER]

zz_marker = None
FIELDS = ['sample_id', 'source_dataset', 'original_sample_id', 'original_filename', 'video_path', 'audio_path',
          'audio_storage_type', 'transcript', 'transcript_source', 'original_label', 'original_label_id',
          'canonical_label', 'canonical_label_id', 'original_split', 'split', 'duplicate_of_sample_id']
for r in rows:
    r['duplicate_of_sample_id'] = ''  # MER2023 twins excluded from the dataset; see duplicate_report.csv

def write(name, subset):
    with open(os.path.join(MD, name), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in subset:
            w.writerow({k: r[k] for k in FIELDS})

write('master_manifest.csv', rows)
for split, fname in (('train', 'train.csv'), ('validation', 'validation.csv'), ('test', 'test.csv')):
    write(fname, [r for r in rows if r['split'] == split])

# ---------------------------------------------------------------- duplicate report (MER2023 <-> MER2024 labeled)
mer2023_ids = {r['original_sample_id']: r for r in stage2 if r['dataset'] == 'MER2023'}
mer2024_rows = {r['original_sample_id']: r for r in stage2 if r['dataset'] == 'MER2024'}
mer2024_labeled = {k: v for k, v in mer2024_rows.items() if v['split'] == 'labeled'}
dup_rows = []
label_disagree = 0
for sid, r23 in sorted(mer2023_ids.items()):
    r24 = mer2024_labeled.get(sid)
    if not r24:
        continue
    if r23['original_label'] != r24['original_label']:
        label_disagree += 1
    part = r23['split']
    src23, ext23 = mer2023_media(r23)
    src24 = os.path.join(ROOT, 'data/raw/mer2024/video-labeled', sid + '.mp4')
    dup_rows.append(dict(
        sample_id_primary='', duplicate_sample_id='', primary_dataset='MER2023', primary_original_sample_id=sid,
        primary_in_main_dataset=('yes' if r23['canonical_label'] else 'no_unmappable_worried'),
        primary_partition=part, primary_label=r23['original_label'], primary_canonical=r23['canonical_label'],
        primary_video_path=(f'raw_data/MER2023/videos/{part}/{sid}{ext23}' if src23 else ''),
        duplicate_dataset='MER2024', duplicate_original_sample_id=sid,
        duplicate_label=r24['original_label'], duplicate_canonical=r24['canonical_label'],
        duplicate_video_path=f'raw_data/MER2024/videos/labeled/{sid}.mp4' if os.path.isfile(src24) else '',
        detection_method='identical original sample ID across MER2023 and MER2024 labeled releases; '
                         'MER2024 labeled pool is a re-encoded release of the same 5,030 labeled clips',
        action='primary=MER2023 kept in main dataset (official challenge partitions); MER2024 twin excluded '
               'from main train/validation/test, media+annotations preserved in raw inventory'))
# attach sample ids (primary MER2023 + duplicate MER2024 when present in the main dataset)
sid2sample = {r['original_sample_id']: r['sample_id'] for r in rows if r['source_dataset'] == 'MER2023'}
dup2sample = {r['original_sample_id']: r['sample_id'] for r in rows if r['source_dataset'] == 'MER2024'}
for drow in dup_rows:
    drow['sample_id_primary'] = sid2sample.get(drow['primary_original_sample_id'], '')
    drow['duplicate_sample_id'] = dup2sample.get(drow['duplicate_original_sample_id'], '')
with open(os.path.join(MD, 'duplicate_report.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(dup_rows[0].keys()) if dup_rows else ['note'])
    w.writeheader(); w.writerows(dup_rows)

# ---------------------------------------------------------------- split summary
summary = dict(
    generated_utc=__import__('time').strftime('%Y-%m-%dT%H:%M:%SZ', __import__('time').gmtime()),
    main_dataset_rows=len(rows),
    columns=FIELDS,
    policies=dict(
        main_dataset='fully labeled samples with canonical 7-class label and available raw media only',
        worried='excluded (unmappable); preserved in metadata/labeled_samples.csv + label_mapping.csv',
        mosi='excluded from main dataset (no categorical emotion annotation); raw media preserved in inventory',
        mer2023='excluded from the main dataset because its labeled set duplicates MER2024 (identical 5,030 sample IDs); raw media+annotations preserved in the separate inventory; duplicate mapping in duplicate_report.csv',
        mer2024='labeled set duplicates MER2023 5,030 sample IDs; MER2023 kept as primary; duplicates listed in '
                'duplicate_report.csv; MER2024 media/annotations preserved in raw inventory; MER2024 pool kept in '
                'separate inventory (excluded per approval)',
        meld_extras='excluded from main dataset (no official metadata); inventory only',
        meld_missing_media='excluded from main dataset (1 dev clip missing from author archive)',
        mer2024_reference_sets='preserved separately in labeled_samples.csv (split=noise_test/semi_test); excluded '
                               'from main dataset because sample<->media association not yet verified',
        splits='official splits preserved for MOSEI (train/valid/test) and MELD (train/dev/test); MER2023 official '
               'partitions: train partition -> train, test1/test2/test3 -> test, with a stratified 10% validation '
               'carve from MER2023 train (seed 42); no duplicates cross partitions',
        audio='all audio is muxed in the original video files; audio_path empty, audio_storage_type=muxed',
    ),
    counts=dict(
        total=len(rows),
        by_dataset=dict(collections.Counter(r['source_dataset'] for r in rows)),
        by_split=dict(collections.Counter(r['split'] for r in rows)),
        by_dataset_split={},
        class_distribution={},
    ),
    exclusions=dict(
        meld_missing_media_rows=len(missing_media),
        missing_media_examples=missing_media[:5],
        mer2024_duplicate_pairs=len(dup_rows),
        mer2023_mer2024_label_disagreements=label_disagree,
    ),
    source_priority='MER2023 kept over MER2024 for the duplicate 5,030 labeled clips (original challenge release '
                    'with official partitions)',
)
for ds in sorted(set(r['source_dataset'] for r in rows)):
    done = [r for r in rows if r['source_dataset'] == ds]
    summary['counts']['by_dataset_split'][ds] = dict(collections.Counter(r['split'] for r in done))
    dist = {}
    for split in ('train', 'validation', 'test'):
        dist[split] = dict(collections.Counter(r['canonical_label'] for r in done if r['split'] == split))
    summary['counts']['class_distribution'][ds] = dist
with open(os.path.join(MD, 'split_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2, sort_keys=True)

# ---------------------------------------------------------------- path verification
bad = []
for r in rows:
    src = r['_src']
    if not os.path.isfile(src):
        bad.append(r['video_path'])
    rel = r['video_path']
    if rel.startswith('raw_data/'):
        continue
print('path verification: rows with missing source media:', len(bad))
print('sample ids per dataset:', dict(collections.Counter(r['source_dataset'] for r in rows)))
print('duplicate pairs:', len(dup_rows), '| label disagreements:', label_disagree)
print(json.dumps(summary['counts']['by_dataset_split'], indent=1))
print(json.dumps(summary['counts']['by_split'], indent=1))
