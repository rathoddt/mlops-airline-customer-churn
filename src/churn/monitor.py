"""Drift monitoring: reference (train) vs current (test / new batch).

Pure scipy tests per feature (KS for numeric, chi-square for categorical) so it runs anywhere;
an Evidently HTML report is added when evidently is installed. Policy from params:
drift if the share of drifted features is >= drift_share_threshold.

    python -m churn.monitor [current_clean.csv]
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from scipy import stats

from .config import CAT_COLS, FEATURES, NUM_COLS, ROOT, load_params


def feature_drift(ref: pd.Series, cur: pd.Series, categorical: bool, p_value: float) -> dict:
    if categorical:
        cats = sorted(set(ref.dropna()) | set(cur.dropna()))
        table = [
            [int((ref == c).sum()) for c in cats],
            [int((cur == c).sum()) for c in cats],
        ]
        pval = float(stats.chi2_contingency(table)[1]) if len(cats) > 1 else 1.0
    else:
        pval = float(stats.ks_2samp(ref.dropna(), cur.dropna()).pvalue)
    return {"p_value": pval, "drifted": bool(pval < p_value)}


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, cfg: dict) -> dict:
    per = {
        c: feature_drift(ref[c], cur[c], c in CAT_COLS, cfg["p_value"])
        for c in FEATURES
        if c in NUM_COLS + CAT_COLS
    }
    share = sum(v["drifted"] for v in per.values()) / len(per)
    return {
        "drift_share": share,
        "threshold": cfg["drift_share_threshold"],
        "drift_detected": bool(share >= cfg["drift_share_threshold"]),
        "features": per,
    }


def push_to_gateway(url: str, report: dict) -> None:
    body = (
        f"churn_drift_share {report['drift_share']}\n"
        f"churn_drift_detected {int(report['drift_detected'])}\n"
    ).encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/metrics/job/churn_monitor", data=body, method="POST"
    )
    urllib.request.urlopen(req, timeout=5)


def _evidently_html(ref: pd.DataFrame, cur: pd.DataFrame, out: Path) -> None:
    try:  # API differs across evidently versions; this targets the 0.4-0.6 Report API
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        return
    rep = Report(metrics=[DataDriftPreset()])
    rep.run(reference_data=ref[FEATURES], current_data=cur[FEATURES])
    rep.save_html(str(out))


def main() -> dict:
    params = load_params()
    cfg = params["monitor"]
    proc = ROOT / params["data"]["processed_dir"]
    ref = pd.read_csv(proc / "train.csv")
    cur = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else proc / "test.csv")

    report = drift_report(ref, cur, cfg)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "drift.json").write_text(json.dumps(report, indent=2))
    _evidently_html(ref, cur, ROOT / "reports" / "drift.html")
    if cfg.get("push_gateway"):
        push_to_gateway(cfg["push_gateway"], report)
    print(
        f"drift share {report['drift_share']:.1%} (threshold {report['threshold']:.0%}) "
        f"-> drift_detected={report['drift_detected']}"
    )
    return report


if __name__ == "__main__":
    main()
