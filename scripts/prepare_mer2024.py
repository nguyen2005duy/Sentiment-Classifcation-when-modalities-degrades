"""Verify/extract available MER2024 labeled videos and join official subtitles.

Preserves original media bytes. Does not synthesize masks or use emotion-reason
descriptions as transcripts. Records the official labeled training pool without
inventing speaker IDs or held-out benchmark splits.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]
hf = ROOT/'data/raw/mer2024/hf'
release = json.loads((ROOT/'data/manifests/mer2024.json').read_text())
asset = next(row for row in release['files'] if row['path']=='video-labeled.zip')
archive = hf/asset['path']
if not archive.is_file() or archive.stat().st_size!=asset['bytes']:
    raise SystemExit('Labeled archive has not finished downloading')
with archive.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
if digest!=asset['sha256']: raise ValueError('Publisher LFS SHA-256 mismatch')
out = ROOT/'data/raw/mer2024/video-labeled'
out.mkdir(parents=True,exist_ok=True)
extracted = {}
with zipfile.ZipFile(archive) as source:
    for info in source.infolist():
        member = PurePosixPath(info.filename)
        if member.is_absolute() or '..' in member.parts or '\\' in info.filename or stat.S_ISLNK(info.external_attr>>16):
            raise ValueError(f'Unsafe archive member: {member}')
        if info.is_dir() or member.suffix.lower()!='.mp4': continue
        name = member.stem
        if name in extracted: raise ValueError(f'Duplicate clip identifier: {name}')
        target = out/member.name
        if target.exists() and target.stat().st_size!=info.file_size:
            raise ValueError(f'Conflicting existing clip: {target}')
        if not target.exists():
            temporary = target.with_suffix('.mp4.partial')
            with source.open(info) as data,temporary.open('wb') as stream: shutil.copyfileobj(data,stream)
            temporary.replace(target)
        extracted[name] = target
with (hf/'label-disdim.csv').open(encoding='utf-8-sig',newline='') as stream:
    label_rows = list(csv.DictReader(stream))
labels = {row['name']:row for row in label_rows}
if len(labels)!=len(label_rows): raise ValueError('Duplicate label identifiers')
with (hf/'label-transcription.csv').open(encoding='utf-8-sig',newline='') as stream:
    text_rows = list(csv.DictReader(stream))
texts = {row['name']:row for row in text_rows}
if len(texts)!=len(text_rows): raise ValueError('Duplicate transcript identifiers')
if set(extracted)!=set(labels):
    raise ValueError(f'Clip/label mismatch: missing={len(set(labels)-set(extracted))}, extra={len(set(extracted)-set(labels))}')
if set(labels)-set(texts): raise ValueError('Missing official transcripts')
records = []
for name in sorted(labels):
    label,text = labels[name],texts[name]
    records.append(dict(dataset='MER2024',sample_id=name,split='train_pool',
                        text=text.get('chinese',''),text_english=text.get('english',''),
                        text_source='official label-transcription.csv subtitles',
                        emotion=label['discrete'],valence=float(label['valence']) if label['valence'].strip() else None,
                        video_path=str(extracted[name].relative_to(ROOT)),source_group_id=None))
manifest = ROOT/'data/manifests/mer2024_labeled.jsonl'
manifest.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in records))
report = dict(status='ready',repo_id=release['repo_id'],revision=release['revision'],
              archive_sha256=digest,clips=len(records),all_clip_label_ids_match=True,
              all_clips_have_subtitles=True,emotion_counts=dict(Counter(row['emotion'] for row in records)),
              valence_range=[min(row['valence'] for row in records if row['valence'] is not None),max(row['valence'] for row in records if row['valence'] is not None)],
              missing_valence_labels=sum(row['valence'] is None for row in records),
              official_split='labeled training pool; official toolkit uses five-fold internal evaluation',
              source_groups_available=False,
              limitations=['No source-video/speaker groups supplied by these CSV files; do not claim speaker-disjoint evaluation',
                           'No synthetic masks generated: separate written modification consent has not been supplied',
                           'Emotion-reason/open-vocabulary annotation files are not used as spoken transcripts'])
(ROOT/'data/manifests/mer2024_labeled.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
