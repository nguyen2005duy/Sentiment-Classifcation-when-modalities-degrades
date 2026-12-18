"""Build a stratified pilot subset from the unified manifest.

Pilot subset: ~6,000 clips (train 4,000 / validation 800 / test 1,200),
stratified by (source_dataset, split) with per-class coverage. Seed 42.
"""
import csv, json, os, random
from collections import defaultdict

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
PKG = os.path.join(PROJ, 'unified_multimodal_emotion')
MAN = os.path.join(PKG, 'metadata/master_manifest.csv')
OUT = os.path.join(PROJ, 'experiments')
os.makedirs(OUT, exist_ok=True)

TARGET = {'train': 4000, 'validation': 800, 'test': 1200}
SEED = 42


def main():
    rows = list(csv.DictReader(open(MAN, encoding='utf-8')))
    rng = random.Random(SEED)
    by_split = defaultdict(list)
    for r in rows:
        by_split[r['split']].append(r)
    picked = []
    for split, target in TARGET.items():
        pool = by_split[split]
        # stratify by dataset; within dataset, shuffle
        by_ds = defaultdict(list)
        for r in pool:
            by_ds[r['source_dataset']].append(r)
        for ds in by_ds:
            rng.shuffle(by_ds[ds])
        total = sum(len(v) for v in by_ds.values())
        for ds, lst in by_ds.items():
            n = max(1, int(round(target * len(lst) / total)))
            n = min(n, len(lst))
            picked += lst[:n]
        # top-up / trim to exact target
        if len([p for p in picked if p['split'] == split]) < target:
            used = {p['sample_id'] for p in picked}
            rest = [r for r in pool if r['sample_id'] not in used]
            rng.shuffle(rest)
            need = target - len([p for p in picked if p['split'] == split])
            picked += rest[:need]
    # dedupe
    seen = set()
    final = []
    for r in picked:
        if r['sample_id'] in seen:
            continue
        seen.add(r['sample_id'])
        final.append(r)
    rng.shuffle(final)
    with open(os.path.join(OUT, 'pilot_subset.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(final[0].keys()))
        w.writeheader(); w.writerows(final)
    from collections import Counter
    print('subset:', len(final))
    print('split:', dict(Counter(r['split'] for r in final)))
    print('dataset:', dict(Counter(r['source_dataset'] for r in final)))
    print('label:', dict(Counter(r['canonical_label'] for r in final)))
    print('with transcript:', sum(1 for r in final if r['transcript'].strip()))


if __name__ == '__main__':
    main()
