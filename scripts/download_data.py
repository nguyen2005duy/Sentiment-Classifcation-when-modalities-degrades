"""Resume provider-linked public downloads; never bypass dataset access gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(item):
    name, asset = item
    status = dict(asset, name=name, checked_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if asset.get('status') in ('access_required','location_pending'):
        return status
    dest = ROOT / asset['path']
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = ROOT / 'data/manifests' / (name + '.json')
    try:
        complete = dest.exists() and record.exists() and json.loads(record.read_text()).get('status') == 'verified'
        if not complete:
            if 'gdrive_id' in asset:
                import gdown
                result = gdown.download(id=asset['gdrive_id'], output=str(dest), quiet=False, resume=True)
                if result is None:
                    raise RuntimeError('Google Drive did not return a file')
            else:
                subprocess.run(['curl', '-fL', '--retry', '5', '--retry-delay', '5', '--connect-timeout', '20', '-C', '-', asset['url'], '-o', str(dest)], check=True)
        if 'bytes' in asset and dest.stat().st_size != asset['bytes']:
            raise ValueError(f"Size mismatch: {dest.stat().st_size} != {asset['bytes']}")
        actual = sha256(dest)
        if 'sha256' in asset and actual != asset['sha256']:
            raise ValueError(f'SHA-256 mismatch: {actual}')
        status.update(status='verified', actual_bytes=dest.stat().st_size, actual_sha256=actual)
    except Exception as error:
        status.update(status='failed', error=str(error))
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status), flush=True)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', nargs='+', default=['mosi_features', 'mosei_features', 'mosi_video', 'mosei_video', 'meld_video'])
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    assets = json.loads((ROOT / 'configs/datasets.json').read_text())
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(download, [(key, assets[key]) for key in args.assets]))
    raise SystemExit(any(result['status'] == 'failed' for result in results))
