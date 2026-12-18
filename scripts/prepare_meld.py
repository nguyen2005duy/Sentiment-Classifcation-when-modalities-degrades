"""Normalize official MELD metadata without changing its dialogue splits."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / 'data/manifests/meld.jsonl'
output.parent.mkdir(parents=True, exist_ok=True)
counts = {}
with output.open('w') as stream:
    for split in ('train', 'dev', 'test'):
        rows = list(csv.DictReader((ROOT / f'third_party/MELD/data/MELD/{split}_sent_emo.csv').open()))
        counts[split] = len(rows)
        for row in rows:
            clip = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
            stream.write(json.dumps(dict(dataset='MELD', split=split, sample_id=f'{split}/{clip}',
                dialogue_id=f"{split}/{row['Dialogue_ID']}", speaker=row['Speaker'], text=row['Utterance'],
                emotion=row['Emotion'], sentiment=row['Sentiment'],
                video_path=f'data/raw/meld/{split}/{clip}')) + '\n')
print(json.dumps(counts))
