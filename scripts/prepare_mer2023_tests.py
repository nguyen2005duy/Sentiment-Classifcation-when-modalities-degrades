"""Unpack authorized MER2023 test releases using the provider's approved guide.

Passwords are read from the locally authorized README and never logged or passed
in shell/process arguments. Original media are preserved; no masks generated.
"""
import csv
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import re
import stat
import libarchive

ROOT=Path(__file__).resolve().parents[1]
hf=ROOT/'data/raw/mer2023/hf'
release=json.loads((ROOT/'data/manifests/mer2023.json').read_text())
keys=dict(re.findall(r'\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|',(hf/'README_AFTER_APPROVAL.md').read_text()))
verified={}
for name in ('test-labels.zip','mer2023test1&2.zip'):
    asset=next(row for row in release['files'] if row['path']==name)
    file=hf/name
    if not file.is_file() or file.stat().st_size!=asset['bytes']: raise RuntimeError(f'Archive pending: {name}')
    with file.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=asset['sha256']: raise ValueError(f'Publisher SHA-256 mismatch: {name}')
    verified[name]=digest
out=ROOT/'data/raw/mer2023/testsets'
out.mkdir(parents=True,exist_ok=True)
labels={}
with libarchive.file_reader(str(hf/'test-labels.zip'),passphrase=keys['test-labels.zip']) as source:
    for member in source:
        name=PurePosixPath(member.pathname)
        if name.is_absolute() or '..' in name.parts or not stat.S_ISREG(member.mode): raise ValueError('Unsafe label member')
        if name.name not in ('test1-label.csv','test2-label.csv','test3-label.csv'): raise ValueError('Unknown label file')
        content=b''.join(member.get_blocks())
        rows=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
        labels[name.stem.removesuffix('-label')]=rows
        destination=out/'labels'/name.name; destination.parent.mkdir(exist_ok=True)
        if destination.exists() and destination.read_bytes()!=content: raise ValueError('Conflicting labels')
        if not destination.exists(): destination.write_bytes(content)
videos={}
with libarchive.file_reader(str(hf/'mer2023test1&2.zip'),passphrase=keys['mer2023test1&2.zip']) as source:
    for member in source:
        name=PurePosixPath(member.pathname)
        if name.is_absolute() or '..' in name.parts or '\\' in member.pathname: raise ValueError('Unsafe media path')
        if stat.S_ISDIR(member.mode): continue
        if not stat.S_ISREG(member.mode): raise ValueError('Non-regular archive member')
        if name.suffix.lower() not in ('.avi','.mp4'): continue
        if name.parts[0] not in ('test1','test2'): raise ValueError('Unexpected test split')
        destination=out.joinpath(*name.parts)
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists() and destination.stat().st_size!=member.size: raise ValueError('Conflicting video')
        if not destination.exists():
            temporary=destination.with_suffix(destination.suffix+'.partial')
            with temporary.open('wb') as stream:
                for block in member.get_blocks(): stream.write(block)
            temporary.replace(destination)
        videos[(name.parts[0],name.stem)]=destination
records=[]
for split,rows in labels.items():
    for row in rows:
        path=videos.get((split,row['name']))
        records.append(dict(dataset='MER2023',sample_id=row['name'],split=split,
                            emotion=row['discrete'],valence=float(row['valence']) if row.get('valence','').strip() else None,
                            text=None,video_path=str(path.relative_to(ROOT)) if path else None,video_available=path is not None))
expected={(split,row['name']) for split,rows in labels.items() if split in ('test1','test2') for row in rows}
if expected!=set(videos): raise ValueError('Test1/test2 video and label sets differ')
(ROOT/'data/manifests/mer2023_tests.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
report=dict(status='test1_test2_ready',revision=release['revision'],verified_archives=verified,
            label_counts={s:len(rows) for s,rows in labels.items()},
            available_videos_by_split={s:sum(row['video_available'] for row in records if row['split']==s) for s in labels},
            limitations=['Train split archives still downloading','Test3 labels are available but media not present in test1&2 archive',
                         'Transcripts not provided by these small archives','No modified/masked MER samples generated'])
(ROOT/'data/manifests/mer2023_tests.json').write_text(json.dumps(report,indent=2)+'\n')
mer2024=ROOT/'data/manifests/mer2024_labeled.jsonl'
if mer2024.exists():
    other={row['sample_id']:row for row in map(json.loads,mer2024.read_text().splitlines())}
    overlap=[row for row in records if row['sample_id'] in other]
    audit=dict(method='exact released sample-ID overlap, no identity inference',
               mer2023_test_ids=len(records),mer2024_labeled_ids=len(other),overlap_count=len(overlap),
               overlap_by_mer2023_split={s:sum(row['split']==s for row in overlap) for s in labels},
               emotion_disagreements=sum(row['emotion']!=other[row['sample_id']]['emotion'] for row in overlap),
               warning='Do not train on the entire MER2024 labeled pool and report MER2023 tests as independent held-out data',
               overlapping_ids=[row['sample_id'] for row in overlap])
    (ROOT/'data/manifests/mer_cross_year_overlap.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k!='overlapping_ids'},indent=2))
print(json.dumps(report,indent=2))
