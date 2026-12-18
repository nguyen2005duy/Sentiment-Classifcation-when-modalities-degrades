"""Safely extract MOSI's provider-linked clips and match official feature IDs."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import pickle
import re
import shutil
import stat
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=['mosi','mosei'],default='mosi')
    args = parser.parse_args()
    dataset = args.dataset
    archive = ROOT/f'downloads/{dataset.upper()}.Raw.zip'
    features = ROOT/f'data/raw/{dataset}/aligned_50.pkl'
    if not archive.exists() or not features.exists():
        raise SystemExit('Pending: verified raw ZIP and aligned_50.pkl are both required')
    assets = json.loads((ROOT/'configs/datasets.json').read_text())
    with features.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
    if digest != assets[dataset+'_features']['sha256']: raise ValueError('Feature SHA-256 mismatch')
    out = ROOT/f'data/raw/{dataset}/videos'
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            member = PurePosixPath(info.filename)
            if member.is_absolute() or '..' in member.parts or '\\' in info.filename:
                raise ValueError(f'Unsafe archive path: {member}')
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode): raise ValueError('Symlink in archive')
            if info.is_dir() or member.suffix.lower() not in ('.mp4','.avi','.mov','.wav'): continue
            dest = out.joinpath(*member.parts)
            dest.resolve().relative_to(out.resolve())
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                if dest.stat().st_size!=info.file_size: raise ValueError(f'Conflicting existing file: {dest}')
                continue
            temp = dest.with_suffix(dest.suffix+'.partial')
            with zipped.open(info) as source, temp.open('wb') as target: shutil.copyfileobj(source,target)
            temp.rename(dest)
    videos = sorted(p for p in out.rglob('*') if p.suffix.lower() in ('.mp4','.avi','.mov'))
    by_key = {}
    for path in videos:
        # MMSA Raw/<video_id>/<utterance_id>.mp4 is the expected release layout.
        by_key.setdefault((path.parent.name,path.stem),[]).append(path)
    with features.open('rb') as stream: data = pickle.load(stream)
    rows, unmatched = [],[]
    for split in ('train','valid','test'):
        part = data[split]
        for index,raw_id in enumerate(part['id']):
            if isinstance(raw_id,(list,tuple,np.ndarray)):
                video,segment = map(str,raw_id[:2])
            else:
                value = str(raw_id)
                if '$_$' in value: video,segment = value.rsplit('$_$',1)
                else:
                    match = re.fullmatch(r'(.+)\[(\d+)\]',value)
                    if not match: raise ValueError(f'Unrecognized ID {value}')
                    video,segment = match.groups()
            candidates = by_key.get((video,segment),[])
            if len(candidates)!=1:
                unmatched.append(dict(split=split,video=video,segment=segment,matches=len(candidates)))
                continue
            rows.append(dict(dataset=dataset.upper(),sample_id=f'{video}$_${segment}',split=split,
                             source_video_id=video,text=str(part['raw_text'][index]),
                             sentiment=float(np.asarray(part['regression_labels'][index]).item()),
                             video_path=str(candidates[0].relative_to(ROOT))))
    report = dict(video_files=len(videos),matched=len(rows),unmatched=unmatched,
                  split_counts={s:sum(r['split']==s for r in rows) for s in ('train','valid','test')})
    (ROOT/f'data/manifests/{dataset}_video_matching.json').write_text(json.dumps(report,indent=2)+'\n')
    if unmatched: raise ValueError(f'{len(unmatched)} unmatched IDs; see matching report; no incomplete manifest emitted')
    (ROOT/f'data/manifests/{dataset}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps({k:v for k,v in report.items() if k!='unmatched'},indent=2))


if __name__=='__main__': main()
