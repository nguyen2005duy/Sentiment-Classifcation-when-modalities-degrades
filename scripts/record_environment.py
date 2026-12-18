"""Record concrete runtime, untouched upstream commits, and installed packages."""
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
repos = {}
for folder in sorted((ROOT/'third_party').iterdir()):
    if not (folder/'.git').is_dir(): continue
    result = subprocess.run(['git','-C',str(folder),'rev-parse','HEAD'],capture_output=True,text=True)
    if result.returncode==0:
        repos[folder.name] = dict(commit=result.stdout.strip(),
            remote=subprocess.check_output(['git','-C',str(folder),'remote','get-url','origin'],text=True).strip(),
            dirty=bool(subprocess.check_output(['git','-C',str(folder),'status','--porcelain','--untracked-files=no'],text=True).strip()),
            untracked_artifacts=bool(subprocess.check_output(['git','-C',str(folder),'ls-files','--others','--exclude-standard'],text=True).strip()))
record = dict(python=sys.version,executable=sys.executable,platform=platform.platform(),repositories=repos)
(ROOT/'results/environment.json').write_text(json.dumps(record,indent=2)+'\n')
freeze = subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
(ROOT/'requirements-lock.txt').write_text(freeze)
print(json.dumps(record,indent=2))
