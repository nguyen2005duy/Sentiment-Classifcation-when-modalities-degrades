"""MEFD masked-test manifest: each recording = one clip, 4 emotion conditions."""
import csv, os

BASE = '/mnt/data/duy-nguyen/additional_data'
ROOT = os.path.join(BASE, 'mefd/extracted/MEFD')
OUT = os.path.join(BASE, 'wav_transcript/experiments/new_manifests/mefd_test_manifest.csv')
MAP = {'ANGER': 'angry', 'SADNESS': 'sad', 'HAPPINESS': 'happy', 'FEAR': 'fearful'}
CANON = {'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3, 'surprised': 4, 'disgusted': 5, 'fearful': 6}

rows = []
for subj in sorted(os.listdir(ROOT)):
    d = os.path.join(ROOT, subj)
    if not os.path.isdir(d):
        continue
    for f in sorted(os.listdir(d)):
        if not f.lower().endswith('.mp4'):
            continue
        emo = f.split('_')[0].upper()
        lab = MAP.get(emo)
        if not lab:
            continue
        rows.append(dict(sample_id=f'MEFD_{subj}_{f[:-4]}', source_dataset='MEFD', split='test',
                         video_path=os.path.join(d, f), original_label=emo,
                         canonical_label=lab, canonical_label_id=CANON[lab],
                         csv_path=os.path.join(d, f[:-4] + '.csv')))
with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('mefd rows:', len(rows))
import collections
print('by label:', dict(collections.Counter(r['canonical_label'] for r in rows)))
print('subjects:', len(set(r['sample_id'].split('_')[1] for r in rows)))
