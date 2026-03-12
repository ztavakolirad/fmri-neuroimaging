#!/usr/bin/env python3
"""Lightweight entrypoint for running the GroupE pipeline modules in order."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ROOT / 'src' / '01_build_fc.py',
    ROOT / 'src' / '03_lme_residuals.py',
]

for script in SCRIPTS:
    print(f"[RUN] {script}")
    result = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
    if result.returncode != 0:
        raise SystemExit(result.returncode)

print('[DONE] Pipeline run completed.')
