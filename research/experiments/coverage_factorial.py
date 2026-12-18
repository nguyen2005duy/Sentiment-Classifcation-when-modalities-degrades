"""How much does one extra pair test add? Descriptive, no training."""
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
lines=['# Joint failure coverage','',
       'Each column gives the percentage of clean-correct predictions that fail under VAT and escape the specified tests, divided by all clean-correct predictions that fail under VAT. Counts pool seeds within a model. This measures coverage of VAT failures only. Adding a pair to all three single tests is an exploratory comparison on the same clips.','',
       '| Corpus | Model | Failures | Singles | + VA | + VT | + AT | All pairs and singles |',
       '|---|---|---:|---:|---:|---:|---:|---:|']
for name in ['TMC','Softmax','EF-TMC']:
    a=np.load(r/f'factorial_{name}.npz')
    assert list(a['condition'][:8])==['C','V','A','T','VA','VT','AT','VAT']
    for d in np.unique(a['dataset']):
        mask=a['dataset']==d
        c=(a['probabilities'].argmax(-1)==a['label'])[:,:,mask]
        fail=c[:,0]&~c[:,7]
        missed=fail & c[:,1:4].all(1)
        n=fail.sum()
        vals=[missed.sum()]+[(missed&c[:,j]).sum() for j in [4,5,6]]+[(missed&c[:,4:7].all(1)).sum()]
        lines.append(f'| {d} | {name} | {n} | '+' | '.join(f'{100*v/n:.2f}%' for v in vals)+' |')
(r/'factorial_coverage.md').write_text('\n'.join(lines)+'\n')
