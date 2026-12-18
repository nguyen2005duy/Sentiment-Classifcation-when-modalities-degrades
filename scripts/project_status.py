"""Print current evidence-backed download and result status."""
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
registry = json.loads((ROOT/'configs/datasets.json').read_text())
snapshot = []
for name,asset in registry.items():
    file = ROOT/f'data/manifests/{name}.json'
    state = json.loads(file.read_text()) if file.exists() else asset
    dest = ROOT/asset.get('path','nonexistent')
    entry = dict(asset=name,status=state.get('status','pending'),
                          bytes=dest.stat().st_size if dest.is_file() else None,
                          chunks_complete=state.get('chunks_complete'),chunks_total=state.get('chunks_total'),
                          reason=state.get('reason'),error=state.get('error'))
    if state.get('local_directory') and state.get('files'):
        directory = ROOT/state['local_directory']
        completed = [item for item in state['files'] if (directory/item['path']).is_file()
                     and (directory/item['path']).stat().st_size==item['bytes']]
        partials = list((directory/'.cache/huggingface/download').rglob('*.incomplete'))
        entry.update(completed_files=len(completed),total_files=len(state['files']),
                     completed_bytes=sum(item['bytes'] for item in completed),expected_bytes=state.get('expected_bytes'),
                     partial_allocated_bytes=sum(path.stat().st_blocks*512 for path in partials),
                     progress_note='completed files await final whole-release verification; partial allocated bytes are unverified')
    snapshot.append(entry)
    print(json.dumps(entry))
snapshot_file = ROOT/'results/download_status.json'
snapshot_file.write_text(json.dumps(dict(checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),assets=snapshot),indent=2)+'\n')
for file in sorted((ROOT/'results').rglob('summary.json')):
    data = json.loads(file.read_text())
    print(json.dumps(dict(result=str(file.relative_to(ROOT)),counts=data['counts'],clean=data['aggregate']['clean'])))
for file in sorted((ROOT/'results').glob('meld_text_*.json')):
    data = json.loads(file.read_text())
    print(json.dumps(dict(result=str(file.relative_to(ROOT)),test=data['test'])))
for file in sorted((ROOT/'results').glob('mosi_spatial_*/spatial_summary.json')):
    data = json.loads(file.read_text())
    print(json.dumps(dict(result=str(file.relative_to(ROOT)),counts=data['counts'],
                          clean_mae=data['aggregate']['clean']['mae'],lower_face_mae=data['aggregate']['lower_face']['mae'])))
