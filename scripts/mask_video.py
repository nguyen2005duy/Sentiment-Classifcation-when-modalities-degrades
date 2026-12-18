"""Render a face-local synthetic occlusion, preserving source audio."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from masked_mer.video import FaceTracker, occlude


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--condition',choices=['lower_face','lower_rectangle','upper_face'],default='lower_face')
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve(): raise ValueError('Output must differ from source')
    if args.output.exists(): raise FileExistsError(args.output)
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened(): raise RuntimeError('Cannot open video')
    fps = cap.get(cv2.CAP_PROP_FPS)
    width,height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0: raise ValueError('Invalid source frame rate')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    tracker, statuses = FaceTracker(), []
    with tempfile.TemporaryDirectory(prefix='masked-mer-') as tmp:
        video = Path(tmp)/'silent.mp4'
        writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
        if not writer.isOpened(): raise RuntimeError('Video encoder unavailable')
        while True:
            ok,frame = cap.read()
            if not ok: break
            box,status = tracker.detect(frame)
            # Failed frames are visibly withheld, never silently left clean.
            if box is None: frame[:] = 0
            else: frame = occlude(frame,box,args.condition)
            writer.write(frame)
            statuses.append(status)
        writer.release(); cap.release()
        if not statuses: raise RuntimeError('No decoded frames')
        subprocess.run(['ffmpeg','-v','error','-n','-i',str(video),'-i',str(args.input),
                        '-map','0:v:0','-map','1:a?','-c:v','libx264','-threads','2','-crf','20',
                        '-c:a','aac','-shortest',str(args.output)],check=True)
    report = dict(source=str(args.input.resolve()), output=str(args.output.resolve()),condition=args.condition,
                  scope='synthetic face-local occlusion, YuNet pilot; failed frames blacked out',
                  frames=len(statuses), counts={s:statuses.count(s) for s in set(statuses)},frame_status=statuses)
    args.output.with_suffix('.mask.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='frame_status'},indent=2))


if __name__ == '__main__': main()
