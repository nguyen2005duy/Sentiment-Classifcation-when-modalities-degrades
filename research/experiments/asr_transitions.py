"""Is lower sensitivity accompanied by fewer harmful changes?"""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]/'results'
pick=json.loads((R/'asr_pick.json').read_text())['pick']
ref=np.load(R/'submission_benchmark.npz')
lines=['# Prediction changes when the ASR input receives noise','',
       'The waveform used for the transcript receives 5 dB SNR white noise while filtered classifier audio and video stay fixed. Percentages use all predictions as the denominator. Harmful means correct to wrong. Recovery means wrong to correct. The resulting accuracy loss equals harmful minus recovery. Rates average over two architectures, three masks and three seeds per clip. Intervals resample whole source groups 4,000 times.','']
for ds in np.unique(ref['dataset']):
    idx=ref['dataset']==ds
    _,g=np.unique(ref['source_group'][idx],return_inverse=True)
    n=g.max()+1
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000).astype(float)
    denom=w@np.bincount(g,minlength=n)
    lines+=[f'## {ds}','','| Training | Harmful (%) | Recovery (%) | Total flips (%) | Accuracy loss (points) |',
           '|---|---:|---:|---:|---:|']
    stats={}
    for name in dict.fromkeys(['base','zero',pick,'noise','filtered','nearest','isotropic']):
        blocks=[]
        for arch in ['TMC','Softmax']:
            b=np.load(R/f'asr_{arch}_{name}.npz')
            np.testing.assert_array_equal(b['sample_id'],ref['sample_id'])
            ok=(b['probabilities'].argmax(-1)==ref['label'])[:,:,idx]
            a=ok[:,[7,8,9]]
            z=ok[:,[10,14,15]]
            loss=(a&~z).mean((0,1))
            rec=(z&~a).mean((0,1))
            blocks.append(np.stack([loss,rec,loss+rec,loss-rec]))
        stats[name]=100*np.mean(blocks,axis=0)
        lines.append('| '+name+' | '+' | '.join(f'{x:.2f}' for x in stats[name].mean(1))+' |')
    lines.append('')
    for k,z in zip(['Harmful','Recovery','Flips','Accuracy loss'],stats[pick]-stats['base']):
        lo,hi=np.percentile((w@np.bincount(g,weights=z,minlength=n))/denom,[2.5,97.5])
        lines.append(f'- {k} change for {pick} vs base in points {z.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]')
    lines.append('')
(R/'asr_transitions.md').write_text('\n'.join(lines)+'\n')
