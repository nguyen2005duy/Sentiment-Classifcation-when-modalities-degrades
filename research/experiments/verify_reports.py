"""Validate local links, predicted sample counts and study definitions."""
from pathlib import Path
import re,csv
root=Path(__file__).resolve().parents[1]
R=root/'results'
reports=['findings/crossed.md','experiments/crossed_protocol.md','experiments/holdout_protocol.md','results/holdout.md','experiments/beam_protocol.md','experiments/redecode_protocol.md','results/beam.md','results/redecode.md','findings/beam_decision.md','experiments/alignment_transfer_protocol.md','results/alignment_mosi.md','findings/offset.md','results/alignment.md','experiments/offset_protocol.md','results/offset.md','experiments/orient_protocol.md','results/orient.md','results/orient_probe.md','experiments/path_balance_protocol.md','experiments/paired_protocol.md','results/paired.md','results/paired_probe.md','findings/drift_decision.md','findings/acoustic_direction.md','findings/three_corpora.md','experiments/drop_protocol.md','experiments/drift_protocol.md','experiments/babble_protocol.md','findings/shared_noise.md','experiments/shared_protocol.md','experiments/noise_protocol.md',
         'experiments/mosi_protocol.md','experiments/anchor_protocol.md','experiments/channel_protocol.md',
         'experiments/rank_protocol.md']+['results/'+k+'.md' for k in ['shared','noise','exact','channel','rank','anchor','mosi_transfer','drop','babble','drift','drift_probe','silent','silent_comparison','severity','phase','replication','joint_speech']]
for path in reports:
    p=root/path
    s=p.read_text()
    for k in re.findall(r'\]\(([^)]+)\)',s):
        if not k.startswith(('https://','http://','#')):assert (p.parent/k.split('#')[0]).exists(),(path,k)
    last=None
    for line in s.splitlines():
        if line.startswith('|'):
            if last is not None:assert line.count('|')==last,(path,line)
            last=line.count('|')
        else:last=None
for name,n in [('orient',48),('paired',72),('shared',72),('noise',24),('exact',18),('channel',102),('rank',48),('anchor',120),('drift',60),('silent',12),('drop',48)]:
    assert len(list((R/f'{name}_runs').glob('*.npz')))==n
for name,n in [('crossed_metrics',3600),('crossed_patterns',1440),('crossed_effects',900),('crossed_comparisons',144),('crossed_repeat',10),('holdout_paths',10),('holdout_summary',20),('holdout_decision',2),('holdout_metrics',720),('holdout_requests',4),('holdout_effects',184),('holdout_audit',1026),('beam_selective',90),('beam_metrics',648),('beam_effects',144),('beam_audit',1758),('beam_cost',2),('redecode_metrics',960),('redecode_effects',108),('redecode_thresholds',12),('alignment_words',9),('alignment_mechanism',18),('alignment_mosi_metrics',288),('alignment_mosi_effects',126),('alignment_mosi_audit',1312),('alignment_batch',40),('alignment_summary',12),('alignment_metrics',576),('alignment_effects',120),('alignment_repeat',192),('alignment_audit',1758),('offset_metrics',648),('offset_effects',128),('offset_audit',1758),('offset_repeat',192),('offset_screen',144),('transfer_asr_metrics',924),('transfer_asr_effects',108),('single_check',36),('path_balance',606),('orient_metrics',2304),('orient_probe_metrics',1296),('transcript_summary',20),('paired_metrics',2688),('paired_probe_metrics',1512),('mosi_metrics',1260),('anchor_metrics',3840),('rank_metrics',1920),('channel_metrics',3840),
               ('shared_metrics',1728),('noise_metrics',960),('exact_metrics',1152),('mosi_paths',117),('drift_metrics',2304),('drift_probe_metrics',1944),('babble_metrics',1620),('drop_probe_metrics',300),('silent_probe_metrics',1296),('phase_metrics',648),('confidence_effects',216),('replication_metrics',1008),('joint_speech_metrics',1944)]:
    with (R/f'{name}.csv').open() as f:
        actual=sum(1 for _ in csv.DictReader(f))
        assert actual==n,(name,actual,n)
print('Checked study report links, Markdown tables, run counts and score tables')
if (R/'severity.md').exists():
    assert (R.parent/'figures/severity.png').stat().st_size>1000
    assert len(list(csv.DictReader((R/'severity_metrics.csv').open())))==1296
