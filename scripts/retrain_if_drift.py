"""Local retraining trigger: run monitor, retrain via DVC only if drift is detected.

Schedule with cron (see README). The MLflow promotion gate still decides whether the new
model replaces the champion.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*cmd: str) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


run(sys.executable, "-m", "churn.monitor")
report = json.loads((ROOT / "reports" / "drift.json").read_text())
if report["drift_detected"]:
    print("Drift detected -> retraining")
    run("dvc", "repro", "train", "evaluate", "predict")
else:
    print("No drift -> nothing to do")
