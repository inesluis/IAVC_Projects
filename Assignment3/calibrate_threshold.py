"""
calibrate_threshold.py — Identity threshold calibration
Finds the optimal cosine similarity threshold from eval_identity.py results.

Reports:
  - EER threshold: where FAR == FRR (equal error rate)
  - Best Rank-1 threshold: maximises Rank-1 identification rate
  - Best F1 threshold: maximises F1 = 2*TP / (2*TP + FP + FN)

Usage
-----
    # After running eval_identity.py:
    python calibrate_threshold.py

    # Custom results file:
    python calibrate_threshold.py --results path/to/identity_eval.json

    # Finer sweep (re-runs eval at more thresholds):
    python calibrate_threshold.py --sweep --cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


_DEFAULT_RESULTS = Path("results/identity_eval.json")


def _eer_threshold(results: list[dict]) -> dict:
    """Threshold where |FAR - FRR| is minimised (Equal Error Rate)."""
    thrs  = np.array([r["threshold"] for r in results])
    fars  = np.array([r["far"]       for r in results])
    frrs  = np.array([r["frr"]       for r in results])
    diffs = np.abs(fars - frrs)
    idx   = int(np.argmin(diffs))
    return {
        "threshold": float(thrs[idx]),
        "far":       float(fars[idx]),
        "frr":       float(frrs[idx]),
        "eer":       float((fars[idx] + frrs[idx]) / 2),
    }


def _best_rank1(results: list[dict]) -> dict:
    r1s  = [r["rank1"]     for r in results]
    best = max(results, key=lambda r: r["rank1"])
    return best


def _best_f1(results: list[dict]) -> dict:
    best = None
    best_f1 = -1.0
    for r in results:
        tp, fp, fn = r["tp"], r["fp"], r["fn"]
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best = {**r, "f1": round(f1, 4)}
    return best or {}


def print_report(results: list[dict]) -> None:
    print("\n=== Threshold Calibration Report ===\n")
    print(f"  {'Threshold':>10}  {'Rank-1':>7}  {'FAR':>7}  {'FRR':>7}")
    print(f"  {'-'*40}")
    for r in results:
        tp, fp, fn = r["tp"], r["fp"], r["fn"]
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        print(f"  {r['threshold']:>10.3f}  {r['rank1']:>7.3f}  "
              f"{r['far']:>7.3f}  {r['frr']:>7.3f}")

    eer = _eer_threshold(results)
    r1  = _best_rank1(results)
    f1  = _best_f1(results)

    print(f"\n  EER threshold:    {eer['threshold']:.3f}  "
          f"(FAR={eer['far']:.3f}, FRR={eer['frr']:.3f}, EER={eer['eer']:.3f})")
    print(f"  Best Rank-1:      {r1['threshold']:.3f}  "
          f"(Rank-1={r1['rank1']:.3f}, FAR={r1['far']:.3f})")
    print(f"  Best F1:          {f1.get('threshold', 0):.3f}  "
          f"(F1={f1.get('f1', 0):.3f})")
    print(f"\n  Recommendation: use EER threshold ({eer['threshold']:.3f}) "
          "for balanced FAR/FRR.")
    print(f"  For stricter security (lower FAR): raise threshold above {eer['threshold']:.3f}")
    print(f"  For higher recall (lower FRR): lower threshold below {eer['threshold']:.3f}")


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Identity threshold calibration")
    p.add_argument("--results", default=str(_DEFAULT_RESULTS),
                   help="Path to identity_eval.json (from eval_identity.py)")
    p.add_argument("--sweep", action="store_true",
                   help="Re-run eval with finer threshold sweep (0.25–0.65, step 0.05)")
    p.add_argument("--data", default="data/identity_eval")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse()

    if args.sweep:
        # Re-run eval_identity with finer thresholds
        import subprocess, sys
        thresholds = [round(t, 2) for t in np.arange(0.25, 0.66, 0.05)]
        thr_args = [str(t) for t in thresholds]
        cmd = [sys.executable, "eval_identity.py",
               "--data", args.data,
               "--threshold"] + thr_args
        if args.cpu:
            cmd.append("--cpu")
        print(f"Running fine sweep: thresholds {thr_args}")
        subprocess.run(cmd, check=True)

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Results not found: {results_path}")
        print("Run eval_identity.py first, then re-run this script.")
        return

    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not results:
        print("Empty results file.")
        return

    print_report(results)

    # Save recommended threshold
    eer = _eer_threshold(results)
    out = {
        "recommended_threshold": eer["threshold"],
        "eer": eer["eer"],
        "far_at_eer": eer["far"],
        "frr_at_eer": eer["frr"],
        "best_rank1_threshold": _best_rank1(results)["threshold"],
        "best_f1_threshold": _best_f1(results).get("threshold"),
    }
    out_path = Path("results/threshold_calibration.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nCalibration saved: {out_path}")


if __name__ == "__main__":
    main()
