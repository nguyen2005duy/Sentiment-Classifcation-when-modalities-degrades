"""CPU raw-video pilot: paired occlusions BEFORE ImageNet ResNet18 encoding.

Audio uses pooled MFCCs; text is supplied separately from manifest transcripts.
Features and failures are cached per clip. No task-trained encoder is claimed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18, ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from masked_mer.video import FaceTracker, occlude, crop_face, CONDITIONS


def audio_features(path):
    import librosa
    result = subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(path),'-vn','-ac','1','-ar','16000','-f','f32le','pipe:1'],capture_output=True)
    audio = np.frombuffer(result.stdout,dtype='<f4')
    if result.returncode or len(audio)<400: return np.zeros(40,np.float32),False
    mfcc = librosa.feature.mfcc(y=audio,sr=16000,n_mfcc=20)
    return np.concatenate([mfcc.mean(1),mfcc.std(1)]).astype(np.float32),True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit-per-split',type=int,default=100,help='0 means all')
    parser.add_argument('--frames',type=int,default=8)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--sampling',choices=['source_balanced','ordered'],default='source_balanced')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--shard-count',type=int,default=1)
    parser.add_argument('--shard-index',type=int,default=0)
    args = parser.parse_args()
    if not 0<=args.shard_index<args.shard_count: raise ValueError('Invalid shard')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(ROOT/'downloads/torch'))
    weights = ResNet18_Weights.IMAGENET1K_V1
    checkpoint = ROOT/'downloads/torch/checkpoints/resnet18-f37072fd.pth'
    if checkpoint.exists():
        with checkpoint.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if not digest.startswith('f37072fd'): raise ValueError('Official ResNet18 hash-prefix mismatch')
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    transform = weights.transforms()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cache = ROOT/'data/processed/video_cache'
    cache.mkdir(parents=True,exist_ok=True)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    rows = [row for row in rows if int(hashlib.sha256(row['sample_id'].encode()).hexdigest(),16)%args.shard_count==args.shard_index]
    if args.sampling=='source_balanced':
        # Label-independent deterministic round-robin over source videos/dialogues.
        # This avoids filling a small pilot from only the first speaker.
        groups = {}
        def sample_hash(value): return hashlib.sha256(f'{args.seed}/{value}'.encode()).hexdigest()
        for row in rows:
            key = (row['split'],row.get('source_video_id',row.get('dialogue_id',row['sample_id'])))
            groups.setdefault(key,[]).append(row)
        keys = sorted(groups,key=lambda key:sample_hash(str(key)))
        for key in keys: groups[key].sort(key=lambda row:sample_hash(row['sample_id']))
        rows = [groups[key][index] for index in range(max(map(len,groups.values()))) for key in keys if index<len(groups[key])]
    counts, selected, failures, records, previews = {},[],[],[],[]
    # Both selection modes are fixed and label-independent.
    for row in rows:
        split = row['split']
        if args.limit_per_split and counts.get(split,0)>=args.limit_per_split: continue
        path = Path(row['video_path'])
        if not path.is_absolute(): path = ROOT/path
        if not path.is_file():
            # Preserve official evaluation denominators; missing media are an
            # explicit unavailable visual/audio observation, never a silent drop.
            failures.append(dict(sample_id=row['sample_id'],error='video_missing'))
            counts[split] = counts.get(split,0)+1
            record = {c:np.zeros(512,np.float32) for c in CONDITIONS}
            record.update(audio=np.zeros(40,np.float32),audio_present=False,visual_present=False,
                          detection_coverage=np.float32(0),usable_coverage=np.float32(0))
            selected.append(row); records.append(record)
            continue
        counts[split] = counts.get(split,0)+1
        identity = dict(source=str(path.resolve()),size=path.stat().st_size,mtime=path.stat().st_mtime_ns,
                        frames=args.frames,encoder='resnet18_IMAGENET1K_V1',detector='yunet2023_v1_nearest_smooth_maxmiss2',mask='v1')
        key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        file = cache/f'{key}.npz'
        if file.exists():
            with np.load(file,allow_pickle=False) as saved: record = {k:saved[k] for k in saved.files}
        else:
            cap = cv2.VideoCapture(str(path))
            nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            tracker, tensors, statuses = FaceTracker(), {c:[] for c in CONDITIONS if c!='missing_visual'}, []
            for frame_index in np.linspace(0,max(0,nframes-1),args.frames,dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame_index))
                ok,frame = cap.read()
                if not ok: statuses.append('decode_failed'); continue
                box,status = tracker.detect(frame)
                statuses.append(status)
                if box is None: continue
                crop_previews = []
                for condition in tensors:
                    crop = crop_face(occlude(frame,box,condition),box)
                    tensors[condition].append(transform(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))))
                    crop_previews.append(cv2.resize(crop,(160,160)))
                if len(previews)<12 and len(tensors['clean'])==1:
                    previews.append(np.hstack(crop_previews))
            cap.release()
            record = {}
            with torch.inference_mode():
                for condition,values in tensors.items():
                    record[condition] = model(torch.stack(values)).mean(0).numpy() if values else np.zeros(512,np.float32)
            record['missing_visual'] = np.zeros(512,np.float32)
            record['audio'],record['audio_present'] = audio_features(path)
            record['detection_coverage'] = np.float32(statuses.count('detected')/args.frames)
            record['usable_coverage'] = np.float32((statuses.count('detected')+statuses.count('propagated'))/args.frames)
            record['visual_present'] = bool(tensors['clean'])
            record['statuses'] = np.asarray(statuses,dtype=str)
            np.savez_compressed(file,**record)
        if not record['visual_present'] or not record['audio_present']:
            failures.append(dict(sample_id=row['sample_id'],error='modality_unavailable',
                                 visual_present=bool(record['visual_present']),audio_present=bool(record['audio_present'])))
        selected.append(row)
        records.append(record)
        if len(selected)%25==0: print(json.dumps(dict(processed=len(selected),counts=counts)),flush=True)
    if not records: raise RuntimeError('No videos available for this manifest')
    arrays = {k:np.stack([r[k] for r in records]) for k in (*CONDITIONS,'audio','detection_coverage','usable_coverage','visual_present','audio_present')}
    np.savez_compressed(args.output,sample_id=np.asarray([r['sample_id'] for r in selected],dtype=str),
                        split=np.asarray([r['split'] for r in selected],dtype=str),**arrays)
    args.output.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    args.output.with_suffix('.failures.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in failures))
    if previews: cv2.imwrite(str(args.output.with_suffix('.qa.jpg')),np.vstack(previews))
    report = dict(encoder='ResNet18 ImageNet1K V1 frozen; mean sampled-frame features',audio='20 MFCC mean+std at 16kHz',
                  conditions=CONDITIONS,config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  counts=counts,mean_detection_coverage=float(arrays['detection_coverage'].mean()),
                  source_counts={split:len({row.get('source_video_id',row.get('dialogue_id',row['sample_id'])) for row in selected if row['split']==split}) for split in counts},
                  available_visual=int(arrays['visual_present'].sum()),available_audio=int(arrays['audio_present'].sum()),
                  limitations=['synthetic face-local occlusion; not physical-mask recordings','YuNet largest/nearest-face pilot, not validated active-speaker tracking',
                               'same usable crops used in all conditions; undetected faces produce zero visual features',
                               'subset pilot if limit-per-split > 0; not a paper reproduction'])
    args.output.with_suffix('.meta.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
