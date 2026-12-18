"""Retry the public MOSEI video transfer after provider quota/transient failures."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for attempt in range(1,49):
    print(json.dumps(dict(attempt=attempt,event='resume_mosei_video',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))),flush=True)
    result = subprocess.run([sys.executable,'-u',str(ROOT/'scripts/download_parallel.py'),
                             '--assets','mosei_video','--workers','16'],cwd=ROOT)
    if result.returncode==0: break
    manifest = ROOT/'data/manifests/mosei_video.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else {}
    print(json.dumps(dict(event='retry_scheduled',after_seconds=1800,status=state.get('status'),error=state.get('error'))),flush=True)
    if attempt==48: raise SystemExit('Retry window exhausted; existing chunks retained')
    time.sleep(1800)
