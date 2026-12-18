"""Build scan-ready manifests for the new datasets (MEFD, RAVDESS, MSP-Face)."""
import csv, json, os, re
from collections import Counter

BASE = '/mnt/data/duy-nguyen/additional_data'
OUT = '/mnt/data/duy-nguyen/additional_data/wav_transcript/experiments/new_manifests'
os.makedirs(OUT, exist_ok=True)

CANON = {'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3, 'surprised': 4, 'disgusted': 5, 'fearful': 6}


def mefd():
    root = os.path.join(BASE, 'mefd/extracted/MEFD')
    rows = []
    for subj in sorted(os.listdir(root)):
        d = os.path.join(root, subj)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith('.mp4'):
                continue
            emo = f.split('_')[0].upper()
            label = {'ANGER': 'angry', 'SADNESS': 'sad', 'HAPPINESS': 'happy', 'FEAR': 'fearful',
                     'NEUTRAL': 'neutral'}.get(emo)
            rows.append(dict(sample_id=f'MEfd_{subj}_{f[:-4]}'.replace(' ', '_'),
                             source_dataset='MEFD', split='all',
                             video_path=os.path.join(d, f),
                             canonical_label=label or '', canonical_label_id=CANON.get(label, '')))
    write('mefd_manifest.csv', rows)


def ravdess():
    man = os.path.join(BASE, 'ravdess/ravdess_manifest.csv')
    rows = []
    for r in csv.DictReader(open(man, encoding='utf-8')):
        vp = r.get('video_path', '').strip()
        if not vp:
            continue
        full = os.path.join(BASE, 'ravdess', vp)
        if not os.path.isfile(full) or not full.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            continue
        rows.append(dict(sample_id=r['sample_id'], source_dataset='RAVDESS', split='all',
                         video_path=full, canonical_label=r.get('canonical_label', ''),
                         canonical_label_id=r.get('canonical_label_id', '')))
    write('ravdess_manifest.csv', rows)


def mspface():
    seg = os.path.join(BASE, 'msp_face/segments')
    parts = {}
    for line in open(os.path.join(BASE, 'msp_face/annotations/Doc/Partitions.txt'), encoding='utf-8'):
        p = line.rsplit(';', 1)
        if len(p) == 2:
            parts[p[1].strip()] = p[0].strip()
    labels = json.load(open(os.path.join(BASE, 'msp_face/annotations/Labels/label_consensus.json'), encoding='utf-8'))
    msp_map = {'Happy': 'happy', 'Angry': 'angry', 'Sad': 'sad', 'Neutral': 'neutral',
               'Disgust': 'disgusted', 'Fear': 'fearful', 'USurprise': 'surprised'}
    rows = []
    for f in sorted(os.listdir(seg)):
        if not f.lower().endswith('.mp4'):
            continue
        lab = labels.get(f)
        raw = ''
        mapped = ''
        if isinstance(lab, list) and lab:
            raw = str(lab[0].get('EmoClass_Major', ''))
            mapped = msp_map.get(raw, 'unmappable')
        split = parts.get(f, 'unlabeled')
        rows.append(dict(sample_id='MSPF_' + f.replace('.mp4', ''), source_dataset='MSP-Face',
                         split=split, video_path=os.path.join(seg, f),
                         original_label=raw, canonical_label=mapped,
                         canonical_label_id=CANON.get(mapped, '')))
    write('mspface_manifest.csv', rows)


def write(name, rows):
    if not rows:
        print(name, 'EMPTY'); return
    fields = list(rows[0].keys())
    with open(os.path.join(OUT, name), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(name, len(rows), dict(Counter(r['source_dataset'] for r in rows)))


if __name__ == '__main__':
    mefd(); ravdess(); mspface()
