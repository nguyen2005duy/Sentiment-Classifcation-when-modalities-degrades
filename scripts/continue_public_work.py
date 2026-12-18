"""Continue already-authorized CPU stages as their current downloads finish.

This runner never requests gated access, sends messages, or uses the GPU.
Stage logs and a durable status JSON make remaining work inspectable.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(ROOT/'speech/bin/python')
states = {}
lock = threading.Lock()


def state(name,status,**details):
    with lock:
        states[name] = dict(status=status,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**details)
        file = ROOT/'results/continuation_status.json'
        temporary = file.with_suffix('.tmp')
        temporary.write_text(json.dumps(states,indent=2)+'\n')
        temporary.replace(file)
    print(json.dumps(dict(stage=name,**states[name])),flush=True)


def run(name,arguments):
    state(name,'running',command=[PYTHON,*arguments])
    env = dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    with (ROOT/f'logs/{name}.log').open('w') as output:
        subprocess.run([PYTHON,*arguments],cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
    state(name,'complete')


def wait_for(name,predicate):
    state(name,'waiting')
    while not predicate(): time.sleep(10)


def spatial():
    try:
        shards = [ROOT/f'data/processed/mosi_shards/shard{i}.npz' for i in range(4)]
        wait_for('mosi_full_extraction',lambda:all(file.exists() and file.with_suffix('.meta.json').exists() for file in shards))
        state('mosi_full_extraction','complete')
        run('mosi_merge',['scripts/merge_video_features.py','--shards',*[str(file) for file in shards],
                         '--manifest','data/manifests/mosi.jsonl','--output','data/processed/mosi_full.npz'])
        for model,training in [('LMF','clean'),('LMF','augmented'),('TFN','clean')]:
            run(f'mosi_spatial_{model.lower()}_{training}',['scripts/run_spatial_neural.py','--model',model,'--training',training])
        run('summarize_spatial',['scripts/summarize_results.py'])
    except Exception as error: state('spatial_workflow','failed',error=str(error))


def meld():
    try:
        asset = json.loads((ROOT/'configs/datasets.json').read_text())['meld_video']
        file = ROOT/asset['path']
        wait_for('meld_download',lambda:file.exists() and file.stat().st_size==asset['bytes'])
        run('meld_video_prepare',['scripts/prepare_meld_video.py'])
    except Exception as error: state('meld_workflow','failed',error=str(error))


def mosei():
    try:
        manifest = ROOT/'data/manifests/mosei_features.json'
        wait_for('mosei_feature_download',lambda:manifest.exists() and json.loads(manifest.read_text()).get('status')=='verified')
        state('mosei_feature_download','complete')
        run('mosei_lmf_clean',['scripts/run_feature_baselines.py','--dataset','mosei','--model','LMF','--threads','2','--epochs','25','--patience','5'])
    except Exception as error: state('mosei_workflow','failed',error=str(error))


if __name__=='__main__':
    (ROOT/'logs').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fn) for fn in (spatial,meld,mosei)]
        for future in futures: future.result()
    run('final_environment',['scripts/record_environment.py'])
    run('final_report',['scripts/summarize_results.py'])
