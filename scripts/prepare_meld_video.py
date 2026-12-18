"""Verify official MELD archive and safely unpack its nested split archives."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
asset = json.loads((ROOT/'configs/datasets.json').read_text())['meld_video']
archive = ROOT/asset['path']
if not archive.exists() or archive.stat().st_size!=asset['bytes']:
    raise SystemExit('Pending: complete MELD download required')
with archive.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
if digest!=asset['sha256']: raise ValueError('MELD archive SHA-256 mismatch')
(ROOT/'data/manifests/meld_video.json').write_text(json.dumps(dict(asset,status='verified',actual_sha256=digest),indent=2)+'\n')
outer = ROOT/'data/raw/meld/archive'
outer.mkdir(parents=True,exist_ok=True)
with tarfile.open(archive) as source:
    for info in source:
        target = outer/info.name
        target.resolve().relative_to(outer.resolve())
        if info.isfile() and target.is_file() and target.stat().st_size==info.size:
            continue
        source.extract(info,outer,filter='data')
counts = {}
ignored_metadata = 0
auxiliary_members = []
recovered_conflicts = []
for nested in sorted(outer.rglob('*.tar.gz')):
    name = nested.name.lower()
    split = next((s for s in ('train','dev','test') if s in name),None)
    if split is None: continue
    dest = ROOT/f'data/raw/meld/{split}'
    dest.mkdir(parents=True,exist_ok=True)
    count = 0
    with tarfile.open(nested) as source:
        for info in source:
            if not info.isfile() or not info.name.lower().endswith('.mp4'): continue
            name = PurePosixPath(info.name)
            if name.is_absolute() or '..' in name.parts: raise ValueError('Unsafe nested archive path')
            filename = name.name
            if filename.startswith('._') or '__MACOSX' in name.parts:
                ignored_metadata += 1
                continue
            prefix = f'final_videos_{split}'
            if filename.startswith(prefix):
                canonical = filename[len(prefix):]
                if not re.fullmatch(r'dia\d+_utt\d+\.mp4',canonical): raise ValueError(f'Unexpected clip name {filename}')
                # These coexist with different unprefixed clips in the provider
                # archive. Preserve the original name; never merge their labels.
                auxiliary_members.append(dict(source=filename,split=split))
            elif not re.fullmatch(r'dia\d+_utt\d+\.mp4',filename): raise ValueError(f'Unexpected clip name {filename}')
            target = dest/filename
            if target.exists() and target.stat().st_size!=info.size:
                # Recover earlier interrupted/misnamed extraction artifacts.
                # Keep their bytes before restoring the exact archive member.
                with target.open('rb') as stream: old_hash = hashlib.file_digest(stream,'sha256').hexdigest()
                backup = ROOT/f'data/raw/meld/extraction_recovery/{split}'/f'{filename}.{old_hash[:12]}.bak'
                backup.parent.mkdir(parents=True,exist_ok=True)
                if not backup.exists(): target.rename(backup)
                recovered_conflicts.append(dict(path=str(target.relative_to(ROOT)),backup=str(backup.relative_to(ROOT)),previous_sha256=old_hash))
            if not target.exists() or target.stat().st_size!=info.size:
                temporary = target.with_suffix('.mp4.partial')
                with source.extractfile(info) as stream, temporary.open('wb') as output: shutil.copyfileobj(stream,output)
                temporary.replace(target)
            count += 1
    counts[split] = counts.get(split,0)+count
import csv
missing = {}
for split in ('train','dev','test'):
    metadata = ROOT/f'third_party/MELD/data/MELD/{split}_sent_emo.csv'
    with metadata.open() as stream:
        rows = list(csv.DictReader(stream))
    missing[split] = [f"dia{r['Dialogue_ID']}_utt{r['Utterance_ID']}.mp4" for r in rows
                      if not (ROOT/f'data/raw/meld/{split}'/f"dia{r['Dialogue_ID']}_utt{r['Utterance_ID']}.mp4").is_file()]
report = dict(archive_sha256=digest,extracted_counts=counts,ignored_metadata_members=ignored_metadata,
              auxiliary_members_preserved_without_renaming=auxiliary_members,recovered_extraction_conflicts=recovered_conflicts,
              missing_expected_clips=missing,all_expected_clips_present=not any(missing.values()))
(ROOT/'data/manifests/meld_extraction.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
