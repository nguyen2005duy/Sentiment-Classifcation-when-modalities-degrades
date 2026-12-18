"""Resumable public HTTP range downloads with strict range/length validation.

No credentials or access gate handling. Provider-approved public URL only.
Completed chunks survive interruption. Imported partial gdown data are retained.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import requests

ROOT = Path(__file__).resolve().parents[1]


def download_asset(name,workers=8):
    asset = json.loads((ROOT/'configs/datasets.json').read_text())[name]
    dest = ROOT/asset['path']
    dest.parent.mkdir(parents=True,exist_ok=True)
    url = asset.get('url') or ('https://drive.usercontent.google.com/download?id='+asset['gdrive_id']+'&export=download&confirm=t')
    probe = requests.get(url,headers={'Range':'bytes=0-0','Accept-Encoding':'identity'},stream=True,timeout=60)
    if probe.status_code != 206 or not probe.headers.get('Content-Range','').startswith('bytes 0-0/'):
        content = next(probe.iter_content(8192),b'').decode('utf-8',errors='replace') if 'text/html' in probe.headers.get('Content-Type','') else ''
        code = probe.status_code
        probe.close()
        if 'Quota exceeded' in content or 'Too many users have viewed' in content:
            raise RuntimeError(f'{name}: provider_quota: Google Drive requests trying again later (up to 24 hours). Existing chunks retained.')
        raise RuntimeError(f'{name}: range download unavailable: {code}')
    total = int(probe.headers['Content-Range'].split('/')[-1])
    probe.close()
    if asset.get('bytes',total)!=total: raise ValueError('Provider file size changed')
    chunk_size = 16*1024*1024
    folder = ROOT/'downloads/chunks'/name
    folder.mkdir(parents=True,exist_ok=True)
    chunks = math.ceil(total/chunk_size)
    status_file = ROOT/'data/manifests'/f'{name}.json'
    status_file.parent.mkdir(parents=True,exist_ok=True)
    def status(state,**extra):
        status_file.write_text(json.dumps(dict(asset,name=name,status=state,remote_bytes=total,
                                               updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra),indent=2)+'\n')
    if not dest.exists():
        # Import contiguous data already fetched by gdown without discarding it.
        partials = list(dest.parent.glob(dest.name+'*.part'))
        if partials:
            source = max(partials,key=lambda p:p.stat().st_size)
            with source.open('rb') as stream:
                index = 0
                while True:
                    content = stream.read(chunk_size)
                    if not content: break
                    file = folder/f'{index:06}.part'
                    if not file.exists(): file.write_bytes(content)
                    index += 1
    def fetch(index):
        start,end = index*chunk_size,min(total,(index+1)*chunk_size)-1
        file = folder/f'{index:06}.part'
        required = end-start+1
        for attempt in range(6):
            current = file.stat().st_size if file.exists() else 0
            if current==required: return required
            if current>required: raise ValueError(f'Oversized chunk {file}')
            begin = start+current
            try:
                with requests.get(url,headers={'Range':f'bytes={begin}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(30,90)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {begin}-{end}/{total}':
                        raise ValueError('Server returned wrong range')
                    with file.open('ab') as stream:
                        for block in response.iter_content(1024*1024):
                            stream.write(block)
                if file.stat().st_size!=required: raise ValueError('Incomplete chunk')
                return required
            except (requests.RequestException,ValueError):
                if attempt==5: raise
                time.sleep(min(2**attempt,30))
    if not dest.exists():
        status('downloading',chunks=chunks,workers=workers)
        finished = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for future in as_completed([executor.submit(fetch,i) for i in range(chunks)]):
                future.result(); finished += 1
                if finished%8==0 or finished==chunks:
                    print(json.dumps(dict(asset=name,chunks_complete=finished,chunks_total=chunks)),flush=True)
                    status('downloading',chunks_complete=finished,chunks_total=chunks,workers=workers)
        merged = dest.with_name(dest.name+'.merging')
        with merged.open('wb') as stream:
            for index in range(chunks):
                with (folder/f'{index:06}.part').open('rb') as chunk: shutil.copyfileobj(chunk,stream,1024*1024)
        if merged.stat().st_size!=total: raise ValueError('Merged file size mismatch')
        merged.rename(dest)
    if dest.stat().st_size!=total: raise ValueError('Existing file size mismatch')
    with dest.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
    if asset.get('sha256',digest)!=digest:
        status('failed',error='SHA-256 mismatch',actual_sha256=digest)
        raise ValueError(f'{name}: SHA-256 mismatch')
    status('verified',actual_bytes=total,actual_sha256=digest)
    print(json.dumps(dict(asset=name,status='verified',bytes=total,sha256=digest)),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets',nargs='+',default=['mosi_features','mosi_video','mosei_features','mosei_video'])
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    for name in args.assets:
        try: download_asset(name,args.workers)
        except Exception as error:
            record = ROOT/f'data/manifests/{name}.json'
            previous = json.loads(record.read_text()) if record.exists() else {}
            previous.update(status='quota_wait' if 'provider_quota' in str(error) else 'failed',error=str(error),
                            updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            record.parent.mkdir(parents=True,exist_ok=True)
            temporary = record.with_suffix('.tmp')
            temporary.write_text(json.dumps(previous,indent=2)+'\n')
            temporary.replace(record)
            print(json.dumps(dict(asset=name,status='failed',error=str(error))),flush=True)
            raise
