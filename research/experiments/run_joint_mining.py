"""Fixed-budget joint degradation mining with no extra inference components."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
import json

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "experiments"))
import run_submission_benchmark as b

torch.set_num_threads(2)
recipe = json.loads(b.STEM.with_suffix('.json').read_text())
args = SimpleNamespace(width=recipe['model_width'], epochs=recipe['epochs'], batch_size=recipe['batch_size'])
archive = np.load(b.STEM.with_suffix('.npz'))
ids, ds, y, emo, groups, fit, cal, val, test, t, a, v, _ = b.load_data()
for index, key in [(cal,'calibration_ids'),(fit,'fit_ids'),(test,'sample_id'),(val,'validation_ids')]:
    assert np.array_equal(ids[index],archive[key])
assert np.array_equal(y[test], archive['label'])
inputs = b.Inputs(t,a,v,torch.device('cpu'))
cells = ['C','V','A','T','VA','VT','AT','VAT']
views = [('s1' if 'V' in c else 'clean','muffled' if 'A' in c else 'clean',
          'whisper' if 'T' in c else 'reference') for c in cells]
cells += ['N95+AT','Dark+AT','VAT+noiseASR']
views += list(b.CONDITIONS.values())[6:9]

def auxiliary(model, inputs, ix, target, epoch):
    # Keep dropout out of the ranking. Only the combined forward needs gradients.
    if epoch < 2:
        return 0.
    model.eval()
    def true_probability(view):
        return model(*inputs.batch(ix,*view))["probs"].gather(1,target[:,None]).flatten()
    with torch.no_grad():
        isolated = torch.stack([true_probability(c) for c in views[:4]])
    joint = true_probability(views[7])
    model.train()
    with torch.no_grad():
        if tag == "isolated":
            score = isolated.amin(0) - joint
        elif tag == "clean":
            score = isolated[0] - joint
        else:
            score = -joint
        chosen = score.topk(max(1,len(ix)//20)).indices
        passed = (isolated[:,chosen] > .5).all(0)
        missed = passed & (joint[chosen] < .5)
        counts.append([epoch,len(chosen),int(passed.sum()),int(missed.sum())])
    return -0.05 * joint[chosen].clamp_min(1e-7).log().mean()

args.auxiliary = auxiliary
for tag in ["isolated","clean","hard"]:
    results, diagnostics = [], []
    for seed in recipe["seeds"]:
        counts = []
        print(tag,seed,flush=True)
        model=b.train_model("TMC",seed,inputs,fit,val,y,emo,args)
        results.append(np.stack([b.infer(model,inputs,test,c) for c in views]))
        diagnostics.append(counts)
    np.savez_compressed(b.STEM.parent/f"mining_{tag}.npz",probabilities=results,condition=cells,
                        model=tag,seeds=recipe["seeds"],sample_id=ids[test],dataset=ds[test],
                        label=y[test],source_group=groups[test],diagnostics=diagnostics)
    print("Saved",tag,flush=True)
