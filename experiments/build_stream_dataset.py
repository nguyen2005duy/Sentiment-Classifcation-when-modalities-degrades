"""Competition-style dataset with SEPARATED modality streams.

For every labeled v2 clip, in ONE folder per split (no modality subfolders):
  <sample_id>.mp4  - video-only stream (original video codec, stream copy)
  <sample_id>.wav  - audio-only stream (16 kHz mono PCM)
  <sample_id>.txt  - transcript (only when available)
and a CSV that holds the paths + source provenance for each sample.

Outputs: /mnt/data/.../kaggle_upload/streams/{train,validation,test}/
"""
import csv, json, os, subprocess, sys
from multiprocessing import Pool

import pandas as pd

P = '/mnt/data/duy-nguyen/additional_data/wav_transcript/unified_multimodal_emotion_v2'
B = '/mnt/data/duy-nguyen/additional_data/kaggle_upload/streams'
ADD = '/mnt/data/duy-nguyen/additional_data'
WORKERS = 10


def build_msp_urls():
    m = {}
    try:
        for line in open(ADD + '/msp_face/annotations/Links/link_videos.txt'):
            parts = line.rstrip('\n').split('\t')
            if len(parts) == 2:
                m[parts[0].replace('.mp4', '')] = parts[1].strip()
    except Exception:
        pass
    return m


MSP_URL = build_msp_urls()
CORPUS = {
    'CMU-MOSEI': ('https://aclanthology.org/P18-1208.pdf', 'CMU research release; media = YouTube creator content (no redistribution)'),
    'MELD': ('https://affective-meld.github.io/', 'research use only; derived from the TV series Friends (no redistribution)'),
    'MER2024': ('https://arxiv.org/abs/2404.17113', 'CC BY-NC-4.0 + gated EULA; no redistribution/handover'),
    'RAVDESS': ('https://zenodo.org/records/1188976', 'CC BY-NC-SA 4.0 (non-commercial)'),
    'MSP-Face': ('https://lab-msp.com/MSP/MSP-Face.html', 'academic license; distributed via YouTube links'),
    'MEFD': ('https://zenodo.org/records/8431504', 'CC-BY-4.0'),
}


def origin_url(r):
    ds = r['source_dataset']
    if ds == 'CMU-MOSEI':
        try:
            vid = r['video_path'].split('/videos/')[1].split('/')[0]
            return f'https://www.youtube.com/watch?v={vid}'
        except Exception:
            return ''
    if ds == 'MSP-Face':
        stem = r['original_filename'].replace('.mp4', '')
        src = stem.rsplit('_', 1)[0]
        return MSP_URL.get(src, '')
    if ds == 'RAVDESS':
        return CORPUS['RAVDESS'][0]
    return CORPUS.get(ds, ('', ''))[0]


def ffmpeg_streams(args):
    sid, src, outdir = args
    vout = os.path.join(outdir, sid + '.mp4')
    aout = os.path.join(outdir, sid + '.wav')
    if os.path.exists(vout) and os.path.getsize(vout) > 0 and (not os.path.exists(aout) or os.path.getsize(aout) > 44):
        return sid, 'exists'
    # video-only stream (copy; fallback re-encode)
    vcmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', src,
            '-map', '0:v:0', '-an', '-c:v', 'copy', '-movflags', '+faststart', vout]
    vok = False
    try:
        p = subprocess.run(vcmd, capture_output=True, timeout=180)
        vok = p.returncode == 0 and os.path.exists(vout) and os.path.getsize(vout) > 0
    except Exception:
        pass
    if not vok:
        try:
            vcmd2 = ['ffmpeg', '-y', '-loglevel', 'error', '-i', src,
                     '-map', '0:v:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                     '-pix_fmt', 'yuv420p', vout]
            p2 = subprocess.run(vcmd2, capture_output=True, timeout=300)
            vok = p2.returncode == 0 and os.path.exists(vout) and os.path.getsize(vout) > 0
        except Exception:
            vok = False
    # audio-only stream (optional: some corpora - e.g. MEFD - are silent video)
    aok = False
    try:
        acmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', src,
                '-map', '0:a:0', '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', aout]
        pa = subprocess.run(acmd, capture_output=True, timeout=300)
        aok = pa.returncode == 0 and os.path.exists(aout) and os.path.getsize(aout) > 44
        if not aok and os.path.exists(aout):
            os.remove(aout)
    except Exception:
        aok = False
    if vok:
        return sid, 'ok'
    return sid, 'err'


def main():
    os.makedirs(B, exist_ok=True)
    # TRAIN = all v2 labeled clips (no validation); TEST = MEFD masked recordings
    rows = list(csv.DictReader(open(P + '/metadata/master_manifest.csv')))
    for r in rows:
        r['split'] = 'train'
    mefd_path = '/mnt/data/duy-nguyen/additional_data/wav_transcript/experiments/new_manifests/mefd_test_manifest.csv'
    if os.path.exists(mefd_path):
        for r in csv.DictReader(open(mefd_path)):
            rows.append(dict(sample_id=r['sample_id'], split='test',
                             canonical_label=r['canonical_label'],
                             canonical_label_id=r['canonical_label_id'],
                             transcript='', source_dataset='MEFD',
                             video_path=os.path.relpath(r['video_path'], P),
                             source_license='CC-BY-4.0',
                             original_sample_id=r['original_label'],
                             original_filename=os.path.basename(r['video_path'])))
    splits = {}
    for r in rows:
        splits.setdefault(r['split'], []).append(r)
    done = 0
    for split, data in splits.items():
        outdir = os.path.join(B, split)
        os.makedirs(outdir, exist_ok=True)
        tasks = [(r['sample_id'], os.path.join(P, r['video_path']), outdir) for r in data]
        print(f'[{split}] processing {len(tasks)} clips', flush=True)
        with Pool(WORKERS) as pool:
            for i, (sid, status) in enumerate(pool.imap_unordered(ffmpeg_streams, tasks)):
                done += 1
                if status == 'err':
                    print('ERR', sid, flush=True)
                if (i + 1) % 1000 == 0:
                    print(f'[{split}] {i+1}/{len(tasks)}', flush=True)
        # CSV
        out_rows = []
        for r in data:
            sid = r['sample_id']
            ds = r['source_dataset']
            text = (r.get('transcript') or '').strip()
            txt_path = ''
            if text:
                with open(os.path.join(outdir, sid + '.txt'), 'w', encoding='utf-8') as f:
                    f.write(text)
                txt_path = sid + '.txt'
            has_v = os.path.exists(os.path.join(outdir, sid + '.mp4'))
            has_a = os.path.exists(os.path.join(outdir, sid + '.wav'))
            mods = '+'.join([m for m, ok in (('video', has_v), ('audio', has_a), ('text', bool(txt_path))) if ok])
            out_rows.append(dict(
                sample_id=sid, split=split,
                canonical_label=r['canonical_label'], canonical_label_id=r['canonical_label_id'],
                video_path=sid + '.mp4' if has_v else '',
                audio_path=sid + '.wav' if has_a else '',
                text_path=txt_path,
                transcript=text,
                modalities=mods,
                source_dataset=ds,
                source_url=origin_url(r),
                corpus_url=CORPUS.get(ds, ('', ''))[0],
                source_license=r.get('source_license', CORPUS.get(ds, ('', ''))[1]),
                original_sample_id=r['original_sample_id'],
                original_filename=r['original_filename'],
            ))
        with open(os.path.join(outdir, split + '.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
        print(f'[{split}] csv written: {len(out_rows)}', flush=True)
    # metadata dir
    mdir = os.path.join(B, 'metadata'); os.makedirs(mdir, exist_ok=True)
    for name in ('label_mapping_additions.csv', 'split_summary_v2.json', 'provenance.csv', 'face_orientation_v2.csv'):
        src = P + '/metadata/' + name
        if os.path.exists(src):
            import shutil; shutil.copy2(src, os.path.join(mdir, name))
    print('DONE')


if __name__ == '__main__':
    main()
