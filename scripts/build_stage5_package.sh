#!/bin/bash
# Stage 5 — materialise the final unified package.
# Media files are hard-linked (original bytes untouched, no extra disk space);
# annotation/transcript files are copied (small, non-media).
set -u -o pipefail
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
PKG=unified_multimodal_emotion
python3 - "$PKG" <<'PYEOF'
import csv, os, shutil, sys, collections
pkg = sys.argv[1]
root = os.getcwd()
rows = list(csv.DictReader(open(os.path.join(pkg, 'metadata/master_manifest.csv'), encoding='utf-8')))

def source_path(r):
    ds = r['source_dataset']
    if ds == 'CMU-MOSEI':
        vid, cid = r['original_sample_id'].split('$_$')
        return os.path.join('data/raw/mosei/videos/Raw', vid, cid + '.mp4')
    if ds == 'MELD':
        return os.path.join('data/raw/meld', r['original_split'], r['original_filename'])
    if ds == 'MER2023':
        part = r['video_path'].split('/')[-2]
        fn = r['video_path'].split('/')[-1]
        base = {'train': 'data/raw/mer2023/full/train', 'test1': 'data/raw/mer2023/testsets/test1',
                'test2': 'data/raw/mer2023/testsets/test2', 'test3': 'data/raw/mer2023/full/test3'}[part]
        return os.path.join(base, fn)
    if ds == 'MER2024':
        return os.path.join('data/raw/mer2024/video-labeled', r['original_filename'])
    raise ValueError(ds)

linked = 0
missing = []
dirs = set()
for r in rows:
    src = source_path(r)
    dst = os.path.join(pkg, r['video_path'])
    d = os.path.dirname(dst)
    if d not in dirs:
        os.makedirs(d, exist_ok=True); dirs.add(d)
    if not os.path.isfile(src):
        missing.append(src); continue
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(os.path.join(root, src), dst)
        linked += 1
    except OSError:
        shutil.copy2(os.path.join(root, src), dst)
        linked += 1
print('media hard-linked:', linked, '| missing:', len(missing))

# CMU-MOSI raw media (kept in the collection; no categorical labels, so not in train/val/test CSVs)
mosi_src = os.path.join('data/raw/mosi/videos/Raw')
mosi_dst = os.path.join(pkg, 'raw_data/CMU-MOSI/videos/Raw')
n = 0
for dirpath, _, files in os.walk(mosi_src):
    rel = os.path.relpath(dirpath, mosi_src)
    out = os.path.join(mosi_dst, rel) if rel != '.' else mosi_dst
    os.makedirs(out, exist_ok=True)
    for f in files:
        s = os.path.join(dirpath, f); d = os.path.join(out, f)
        if os.path.exists(d): os.remove(d)
        try: os.link(os.path.join(root, s), d)
        except OSError: shutil.copy2(os.path.join(root, s), d)
        n += 1
print('MOSI raw clips hard-linked:', n)

# annotation / transcript files (copies, small)
ann = [
    ('downloads/mosei_labels/data/CMU_MOSEI_Labels.csd', 'raw_data/CMU-MOSEI/annotations/CMU_MOSEI_Labels.csd'),
    ('data/raw/mosei/aligned_50.pkl', 'raw_data/CMU-MOSEI/annotations/aligned_50.pkl'),          # hard-link (4.7 GB, no copy)
    ('data/raw/mosi/aligned_50.pkl', 'raw_data/CMU-MOSI/annotations/aligned_50.pkl'),            # hard-link (351 MB, no copy)
    ('third_party/MELD/data/MELD/train_sent_emo.csv', 'raw_data/MELD/annotations/train_sent_emo.csv'),
    ('third_party/MELD/data/MELD/dev_sent_emo.csv', 'raw_data/MELD/annotations/dev_sent_emo.csv'),
    ('third_party/MELD/data/MELD/test_sent_emo.csv', 'raw_data/MELD/annotations/test_sent_emo.csv'),
    ('data/raw/mer2023/full/train-label.csv', 'raw_data/MER2023/annotations/train-label.csv'),
    ('data/raw/mer2023/testsets/labels/test1-label.csv', 'raw_data/MER2023/annotations/test1-label.csv'),
    ('data/raw/mer2023/testsets/labels/test2-label.csv', 'raw_data/MER2023/annotations/test2-label.csv'),
    ('data/raw/mer2023/testsets/labels/test3-label.csv', 'raw_data/MER2023/annotations/test3-label.csv'),
    ('data/raw/mer2023/full/train_readme.md', 'raw_data/MER2023/annotations/train_readme.md'),
    ('data/raw/mer2023/hf/README_AFTER_APPROVAL.md', 'raw_data/MER2023/annotations/README_AFTER_APPROVAL.md'),
    ('data/raw/mer2024/hf/label-disdim.csv', 'raw_data/MER2024/annotations/label-disdim.csv'),
    ('data/raw/mer2024/hf/label-transcription.csv', 'raw_data/MER2024/annotations/label-transcription.csv'),
    ('data/raw/mer2024/hf/final-EMER-reason.csv', 'raw_data/MER2024/annotations/final-EMER-reason.csv'),
    ('data/raw/mer2024/hf/final-openset-chinese.csv', 'raw_data/MER2024/annotations/final-openset-chinese.csv'),
    ('data/raw/mer2024/hf/final-openset-english.csv', 'raw_data/MER2024/annotations/final-openset-english.csv'),
    ('data/raw/mer2024/hf/reference-noise.csv', 'raw_data/MER2024/annotations/reference-noise.csv'),
    ('data/raw/mer2024/hf/reference-semi.csv', 'raw_data/MER2024/annotations/reference-semi.csv'),
    ('downloads/mer2024_unlabeled_subtitle.csv', 'raw_data/MER2024/annotations/unlabeled-with-test2noise-subtitle.csv'),
    ('data/raw/mer2024/hf/README_AFTER_APPROVAL.md', 'raw_data/MER2024/annotations/README_AFTER_APPROVAL.md'),
]
copied = 0
for src, dst in ann:
    if not os.path.isfile(src):
        print('ANNOTATION MISSING:', src); continue
    dstp = os.path.join(pkg, dst)
    os.makedirs(os.path.dirname(dstp), exist_ok=True)
    if os.path.exists(dstp): os.remove(dstp)
    if src.endswith('.pkl'):
        try: os.link(os.path.join(root, src), dstp)
        except OSError: shutil.copy2(src, dstp)
    else:
        shutil.copy2(src, dstp)
    copied += 1
print('annotation files placed:', copied)

# verify
bad = [r for r in rows if not os.path.isfile(os.path.join(pkg, r['video_path']))]
print('manifest rows:', len(rows), '| unresolvable package paths:', len(bad))
counts = collections.Counter(os.path.dirname(os.path.dirname(r['video_path'])) for r in rows)
print('media per dataset dir:', dict(counts))
PYEOF
echo "=== package tree (depth 3) ==="
find "$PKG" -maxdepth 3 -type d | sort
echo "=== sizes (apparent vs real) ==="
du -sh "$PKG" 2>/dev/null
du -sh --apparent-size "$PKG" 2>/dev/null
echo "=== file counts ==="
echo "hard-linked media: $(find "$PKG/raw_data" -type f -name '*.mp4' -o -type f -name '*.avi' | wc -l)"
echo "metadata: $(ls "$PKG/metadata" | wc -l) files | reports: $(ls "$PKG/reports" | wc -l) | annotations: $(find "$PKG/raw_data" -path '*annotations*' -type f | wc -l)"
df -h /mnt/data | tail -1
echo "=== done marker ==="
touch logs/stage5_package.done
