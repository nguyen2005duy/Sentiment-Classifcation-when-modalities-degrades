"""Audit exact duplicates across available official files. Preserve official scores."""
from pathlib import Path
import json,hashlib,csv
from collections import defaultdict
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
rows=[json.loads(line) for line in (root/'data/processed/mosi_full.jsonl').read_text().splitlines()]
groups=defaultdict(list)
missing=[]
for row in rows:
    path=root/row['video_path']
    if not path.exists():
        missing.append(row['sample_id']);continue
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    groups[digest].append(row)
dup=[]
for key,g in groups.items():
    if len(g)<2:continue
    for row in g:
        dup.append(dict(sha256=key,sample_id=row['sample_id'],split=row['split'],source=row['source_video_id'],
                        sign=(row['sentiment']>0)-(row['sentiment']<0),cross_split=int(len({r['split'] for r in g})>1)))
with (R/'mosi_duplicates.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=dup[0]);w.writeheader();w.writerows(dup)
print(len(rows),'manifest entries',len(missing),'unavailable',len(groups),'distinct video files',len(dup),'rows with duplicates',sum(r['cross_split'] for r in dup),'rows across splits')
