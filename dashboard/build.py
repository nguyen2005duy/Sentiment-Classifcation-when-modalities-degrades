"""Build one self-contained, offline dashboard from the repository's aggregate results."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / 'research' / 'results'
SETS = ('CMU-MOSEI', 'MELD')
CELLS = ('C', 'V', 'A', 'T', 'VA', 'VT', 'AT', 'VAT')
MODELS = ('Softmax', 'TMC', 'EF-TMC')
METRICS = ('uar', 'acc2', 'macro_f1', 'ece', 'flips')
VIEWS = ('mask', 'visible', 'absent')
SPLITS = ('beam', 'holdout')


def rows(name):
    with (RESULTS / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def group_average(records, models, seeds, action):
    keys = {(m, str(s)) for m in models for s in seeds}
    if len(records) != len(keys) or {(r['model'], r['seed']) for r in records} != keys:
        raise ValueError(f'Thiếu hoặc trùng lần chạy tại {action}')
    out = {metric: 100 * mean(float(r[metric]) for r in records) for metric in METRICS}
    if not all(0 <= v <= 100 for v in out.values()):
        raise ValueError(f'Chỉ số ngoài phạm vi tại {action}')
    return out


def factorial():
    data = list(rows('factorial_metrics'))
    out = {}
    for ds in SETS:
        out[ds] = {}
        for model in ('all', *MODELS):
            wanted = MODELS if model == 'all' else (model,)
            cells = {}
            for code in CELLS:
                part = [r for r in data if r['dataset'] == ds and r['model'] in wanted
                        and r['condition'] == code]
                result = group_average(part, wanted, range(42, 45), (ds, model, code))
                cells[code] = result
                if abs(result['uar'] - cells['C']['uar'] - 100 * mean(
                        float(r['uar_minus_clean']) for r in part)) > 1e-6:
                    raise ValueError('Chênh lệch UAR không khớp')
            out[ds][model] = cells
    return out


def switches(row):
    """WW WS SW SS, first letter = direct audio, second = Whisper."""
    n = direct = text = 0
    for i in range(16):
        code = format(i, '04b')
        count = int(row['p' + code])
        a, b, c, d = code
        text += count * ((a != b) + (c != d))
        direct += count * ((a != c) + (b != d))
        n += count
    if n <= 0 or n != int(row['n']):
        raise ValueError('Tổng số mẫu quyết định không khớp')
    return 50 * text / n, 50 * direct / n


def crossed():
    raw = [r for r in rows('crossed_patterns') if r['method'] == 'matched']
    effects = {(r['split'], r['dataset'], r['view'], r['metric']): r
               for r in rows('crossed_effects') if r['method'] == 'matched'}
    out = {}
    for split in SPLITS:
        for ds in SETS:
            for view in VIEWS:
                base = [r for r in raw if (r['split'], r['dataset'], r['view']) == (split, ds, view)]
                sizes = [{int(r['n']) for r in base if r['label'] == y} for y in '01']
                if any(len(s) != 1 for s in sizes):
                    raise ValueError('Số mẫu mỗi lớp không nhất quán')
                for model, field in [('all', 'score'), ('TMC', 'tmc'), ('Softmax', 'softmax')]:
                    archs = MODELS[:2] if model == 'all' else (model,)
                    rr = [r for r in base if r['arch'] in archs]
                    # Equal numbers of rows per label, architecture and seed ensure class balance.
                    keys = {(a, str(s), y) for a in archs for s in range(42, 48) for y in '01'}
                    if len(rr) != len(keys) or {(r['arch'], r['seed'], r['label']) for r in rr} != keys:
                        raise ValueError('Thiếu hoặc trùng tổ hợp của thí nghiệm đổi nhiễu')
                    t, a = map(mean, zip(*(switches(r) for r in rr)))
                    values = {'text': t, 'audio': a, 'difference': t - a}
                    for metric, value in values.items():
                        ref = effects[split, ds, view, metric]
                        if not math.isclose(value, float(ref[field]), abs_tol=1e-6):
                            raise ValueError(f'Sai khác ở {ds}, {view}, {model}, {metric}')
                    values['n'] = sum(next(iter(s)) for s in sizes)
                    if model == 'all' and view == 'mask':
                        ref = effects[split, ds, view, 'difference']
                        values['ci'] = [float(ref[k]) for k in ('family_low', 'family_high')]
                    out['/'.join((split, ds, view, model))] = values
    return out


def render():
    page = (ROOT / 'template.html').read_text(encoding='utf-8')
    data = json.dumps({'factorial': factorial(), 'crossed': crossed()}, allow_nan=False)
    return page.replace('/*DATA*/', data).replace('/*APP*/', (ROOT / 'ui.js').read_text(encoding='utf-8'))


if __name__ == '__main__':
    (ROOT / 'index.html').write_text(render(), encoding='utf-8')
    print('Dashboard OK: 64 điều kiện, 36 cấu hình đổi nhiễu.')
