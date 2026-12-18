"""Merge disjoint extraction shards and validate against the canonical manifest."""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--shards',type=Path,nargs='+',required=True)
parser.add_argument('--manifest',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args = parser.parse_args()
records,metadata,failures = [],[],[]
arrays = {}
for shard in args.shards:
    data = np.load(shard,allow_pickle=False)
    for key in data.files: arrays.setdefault(key,[]).append(data[key])
    records.extend(json.loads(line) for line in shard.with_suffix('.jsonl').read_text().splitlines())
    metadata.append(json.loads(shard.with_suffix('.meta.json').read_text()))
    failures.extend(shard.with_suffix('.failures.jsonl').read_text().splitlines())
arrays = {key:np.concatenate(parts) for key,parts in arrays.items()}
ids = list(arrays['sample_id'])
expected = [json.loads(line)['sample_id'] for line in args.manifest.read_text().splitlines()]
assert len(ids)==len(set(ids)), 'Duplicated samples across shards'
assert set(ids)==set(expected), 'Missing/extra samples versus manifest'
assert ids==[row['sample_id'] for row in records], 'Misaligned shard rows'
order = np.argsort(arrays['sample_id'])
arrays = {key:value[order] for key,value in arrays.items()}
records = [records[index] for index in order]
for key in ('audio','clean','lower_face','lower_rectangle','upper_face'):
    if not np.isfinite(arrays[key]).all(): raise ValueError(f'Non-finite feature: {key}')
args.output.parent.mkdir(parents=True,exist_ok=True)
np.savez_compressed(args.output,**arrays)
args.output.with_suffix('.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
args.output.with_suffix('.failures.jsonl').write_text('\n'.join(failures)+('\n' if failures else ''))
report = dict(shards=[str(s) for s in args.shards],shard_metadata=metadata,
              counts={s:int(np.sum(arrays['split']==s)) for s in np.unique(arrays['split'])},
              source_counts={s:len({r.get('source_video_id',r.get('dialogue_id',r['sample_id'])) for r in records if r['split']==s}) for s in np.unique(arrays['split'])},
              mean_detection_coverage=float(arrays['detection_coverage'].mean()),
              available_visual=int(arrays['visual_present'].sum()),available_audio=int(arrays['audio_present'].sum()),
              canonical_sample_ids_match=True,all_features_finite=True)
args.output.with_suffix('.meta.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
