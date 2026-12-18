"""Download an authorized MER release, pinned to its resolved revision.

Uses the existing local HF login. Does not accept access terms, extract archives,
modify samples, or expose credentials. HF download metadata supports resumption.
"""
import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import HfApi, get_token, snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=['mer2023','mer2024'],required=True)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    repo = f'MERChallenge/{args.dataset.upper()}'
    token = get_token()
    if not token: raise RuntimeError('Local Hugging Face login required; run speech/bin/hf auth login')
    api = HfApi(token=token)
    api.auth_check(repo_id=repo,repo_type='dataset')
    info = api.dataset_info(repo,files_metadata=True)
    destination = ROOT/f'data/raw/{args.dataset}/hf'
    destination.mkdir(parents=True,exist_ok=True)
    manifest = ROOT/f'data/manifests/{args.dataset}.json'
    manifest.parent.mkdir(parents=True,exist_ok=True)
    files = []
    for item in info.siblings:
        lfs = asdict(item.lfs) if is_dataclass(item.lfs) else (item.lfs or {})
        files.append(dict(path=item.rfilename,bytes=item.size,sha256=lfs.get('sha256')))
    state = dict(dataset=args.dataset,repo_id=repo,revision=info.sha,
                 local_directory=str(destination.relative_to(ROOT)),
                 expected_bytes=sum(item['bytes'] or 0 for item in files),files=files,
                 note='Authorized download only; no modified/masked derivatives are generated.')
    def save(status,**details):
        state.update(status=status,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**details)
        temporary = manifest.with_suffix('.tmp')
        temporary.write_text(json.dumps(state,indent=2)+'\n')
        temporary.replace(manifest)
        print(json.dumps(dict(dataset=args.dataset,status=status,revision=info.sha,**details)),flush=True)
    try:
        save('downloading',expected_bytes=state['expected_bytes'])
        small = [item['path'] for item in files if (item['bytes'] or 0)<8*1024**3]
        if small:
            snapshot_download(repo,repo_type='dataset',revision=info.sha,token=token,
                              local_dir=str(destination),allow_patterns=small,max_workers=args.workers)
        save('downloading_large_archives')
        snapshot_download(repo,repo_type='dataset',revision=info.sha,token=token,
                          local_dir=str(destination),max_workers=args.workers)
        save('verifying')
        for item in files:
            file = destination/item['path']
            if not file.is_file() or file.stat().st_size!=item['bytes']:
                raise ValueError(f"Missing/incomplete file: {item['path']}")
            if item['sha256']:
                with file.open('rb') as stream: actual = hashlib.file_digest(stream,'sha256').hexdigest()
                if actual!=item['sha256']: raise ValueError(f"SHA-256 mismatch: {item['path']}")
                item['verified_sha256'] = actual
            else:
                item['verification'] = 'downloaded pinned revision; size checked; no publisher LFS SHA-256'
            print(json.dumps(dict(verified_file=item['path'],bytes=item['bytes'])),flush=True)
        save('verified',actual_bytes=sum((destination/item['path']).stat().st_size for item in files))
    except Exception as error:
        save('failed',error=f'{type(error).__name__}: {error}')
        raise


if __name__=='__main__': main()
