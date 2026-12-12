"""Run the pipeline end-to-end on synthetic data (writes to data/raw - use a scratch clone)."""

import subprocess
import sys

from churn.synthetic import make_raw

make_raw(3000, seed=1, messy=True).to_csv("data/raw/train.csv", index=False)
make_raw(800, seed=2, messy=True).to_csv("data/raw/test.csv", index=False)
for cmd in (
    ["churn.data", "validate"],
    ["churn.data", "prepare"],
    ["churn.data", "clean"],
    ["churn.train", "--no-mlflow"],
    ["churn.evaluate"],
    ["churn.predict"],
    ["churn.monitor"],
):
    subprocess.run([sys.executable, "-m", *cmd], check=True)
