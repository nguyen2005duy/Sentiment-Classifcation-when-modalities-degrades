"""Integrate RAVDESS (audio-visual) + MSP-Face (7 mappable classes) into an
extended unified dataset v2.

- original 31,631 rows kept unchanged (16-column schema)
- RAVDESS: audio-visual clips only, 7 mappable emotions (calm excluded);
  actor-group split: actors 01-17 train / 18-20 validation / 21-24 test
- MSP-Face: segments present on disk whose consensus class maps to our 7 classes
  (Contempt / Other / no-consensus excluded); official Train/Validation/Test split
- media hard-linked under unified_multimodal_emotion_v2/raw_data/<Corpus>/
- face-orientation stats joined into metadata/face_orientation_v2.csv
Outputs: unified_multimodal_emotion_v2/{metadata,configs,reports}/
"""
import csv, json, os, shutil
from collections import Counter

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
PKG1 = os.path.join(PROJ, 'unified_multimodal_emotion')
ADD = '/mnt/data/duy-nguyen/additional_data'
PKG2 = os.path.join(PROJ, 'unified_multimodal_emotion_v2')
RAW2 = os.path.join(PKG2, 'raw_data')
META2 = os.path.join(PKG2, 'metadata')
os.makedirs(META2, exist_ok=True)

CANON = {'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3, 'surprised': 4, 'disgusted': 5, 'fearful': 6}
MSP_MAP = {'H': 'happy', 'A': 'angry', 'S': 'sad', 'N': 'neutral',
           'D': 'disgusted', 'F': 'fearful', 'U': 'surprised'}
FIELDS = ['sample_id', 'source_dataset', 'original_sample_id', 'original_filename', 'video_path',
          'audio_path', 'audio_storage_type', 'transcript', 'transcript_source', 'original_label',
          'original_label_id', 'canonical_label', 'canonical_label_id', 'original_split', 'split',
          'duplicate_of_sample_id']


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_orientation():
    orient = {}
    p = os.path.join(PKG1, 'metadata/face_orientation/face_orientation_report.csv')
    for r in csv.DictReader(open(p, encoding='utf-8')):
        orient[r['sample_id']] = r
    for ds, base in (('ravdess', 'ravdess'), ('mspface', 'mspface')):
        p = os.path.join(PROJ, f'experiments/new_scan/{ds}/report.csv')
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding='utf-8')):
                orient[r['sample_id']] = r
    return orient


def main():
    rows = []
    # ---------- original v1 rows ----------
    for r in csv.DictReader(open(os.path.join(PKG1, 'metadata/master_manifest.csv'), encoding='utf-8')):
        rows.append({k: r.get(k, '') for k in FIELDS})

    # ---------- RAVDESS audio-visual ----------
    rv_src = os.path.join(ADD, 'ravdess')
    rv = list(csv.DictReader(open(os.path.join(rv_src, 'ravdess_manifest.csv'), encoding='utf-8')))
    n_rv = 0
    for r in rv:
        if r['modality'] != 'audio-visual' or not r['canonical_label']:
            continue
        actor = int(r['actor_id'])
        split = 'train' if actor <= 17 else ('validation' if actor <= 20 else 'test')
        src = os.path.join(rv_src, r['video_path'])
        if not os.path.isfile(src):
            continue
        dst = os.path.join(RAW2, 'RAVDESS', 'audio_visual', r['filename'])
        link(src, dst)
        rows.append(dict(sample_id=r['sample_id'], source_dataset='RAVDESS',
                         original_sample_id=r['sample_id'], original_filename=r['filename'],
                         video_path=os.path.relpath(dst, PKG2), audio_path='',
                         audio_storage_type='muxed', transcript='',
                         transcript_source='not_available',
                         original_label=r['emotion_label'],
                         original_label_id=r['emotion_id'],
                         canonical_label=r['canonical_label'],
                         canonical_label_id=r['canonical_label_id'],
                         original_split='actor_group', split=split, duplicate_of_sample_id=''))
        n_rv += 1

    # ---------- MSP-Face ----------
    sp_src = os.path.join(ADD, 'msp_face')
    seg_dir = os.path.join(sp_src, 'segments')
    segs = set(f for f in os.listdir(seg_dir) if f.endswith('.mp4'))
    cons = json.load(open(os.path.join(sp_src, 'annotations/Labels/label_consensus.json'), encoding='utf-8'))
    parts = {}
    for line in open(os.path.join(sp_src, 'annotations/Doc/Partitions.txt'), encoding='utf-8'):
        p = line.rsplit(';', 1)
        if len(p) == 2:
            parts[p[1].strip()] = p[0].strip()
    split_map = {'Train': 'train', 'Validation': 'validation', 'Test': 'test'}
    n_sp = 0
    for f in sorted(segs):
        v = cons.get(f)
        if not isinstance(v, list) or not v:
            continue
        entry = v[0]
        code = entry.get('EmoClass_Major', '')
        canonical = MSP_MAP.get(code)
        if not canonical:
            continue
        split = split_map.get(parts.get(f, ''), '')
        if not split:
            continue
        src = os.path.join(seg_dir, f)
        dst = os.path.join(RAW2, 'MSP-Face', 'segments', f)
        link(src, dst)
        rows.append(dict(sample_id='MSPF_' + f[:-4], source_dataset='MSP-Face',
                         original_sample_id=f, original_filename=f,
                         video_path=os.path.relpath(dst, PKG2), audio_path='',
                         audio_storage_type='muxed', transcript='',
                         transcript_source='not_available',
                         original_label=code, original_label_id=entry.get('SpkrID', ''),
                         canonical_label=canonical, canonical_label_id=CANON[canonical],
                         original_split=parts.get(f, ''), split=split, duplicate_of_sample_id=''))
        n_sp += 1

    # ---------- write 16-column CSVs ----------
    def write(name, data):
        with open(os.path.join(META2, name), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader(); w.writerows(data)
    write('master_manifest.csv', rows)
    for split in ('train', 'validation', 'test'):
        write(f'{split}.csv', [r for r in rows if r['split'] == split])

    # ---------- orientation join ----------
    orient = load_orientation()
    cols = ['sample_id', 'source_dataset', 'split', 'canonical_label',
            'face_detection_rate', 'frontal_ratio', 'near_frontal_ratio', 'side_facing_ratio',
            'profile_ratio', 'mean_yaw', 'mean_pitch', 'mean_roll', 'face_orientation',
            'max_faces', 'multi_face_ratio', 'single_face_clean']
    with open(os.path.join(META2, 'face_orientation_v2.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            o = orient.get(r['sample_id'], {})
            w.writerow({k: o.get(k, '') for k in cols[:5]} | {k: o.get(k, '') for k in cols[5:]}
                       | {'sample_id': r['sample_id'], 'source_dataset': r['source_dataset'],
                          'split': r['split'], 'canonical_label': r['canonical_label']})

    # ---------- summaries ----------
    import collections
    by_ds = collections.Counter(r['source_dataset'] for r in rows)
    by_split = collections.Counter(r['split'] for r in rows)
    by_label = collections.Counter(r['canonical_label'] for r in rows)
    summary = dict(total_rows=len(rows), by_dataset=dict(by_ds), by_split=dict(by_split),
                   by_label=dict(by_label),
                   added=dict(RAVDESS=n_rv, MSP_Face=n_sp),
                   note='v1 rows unchanged; new corpora use 7 mappable classes only. RAVDESS split is actor-group (01-17 train, 18-20 val, 21-24 test). MSP-Face uses official partitions.')
    json.dump(summary, open(os.path.join(META2, 'split_summary_v2.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))

    # label mapping additions
    with open(os.path.join(META2, 'label_mapping_additions.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['source_dataset', 'original_label', 'canonical_label', 'canonical_label_id', 'status'])
        for code, lab in MSP_MAP.items():
            w.writerow(['MSP-Face', code, lab, CANON[lab], 'mapped'])
        for code in ('C', 'O', 'X'):
            w.writerow(['MSP-Face', code, '', '', 'unmappable / not used'])
        for emo in ('neutral', 'happy', 'sad', 'angry', 'fearful', 'disgusted', 'surprised'):
            w.writerow(['RAVDESS', emo, emo, CANON[emo], 'mapped'])
        w.writerow(['RAVDESS', 'calm', '', '', 'unmappable (not in canonical 7)'])
    print('wrote', META2)


if __name__ == '__main__':
    main()
