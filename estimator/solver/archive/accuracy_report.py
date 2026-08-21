"""
Accuracy@threshold report for the meeting, in Dr. Ma's format.
Reports joint (rotation AND translation) accuracy at several thresholds,
PnP-only vs gated depth+ICP.

Uses deployed_batch.csv if present (deployed pipeline), else ab_gated_results.csv.
Run:  python3 accuracy_report.py
"""
import os, csv
import numpy as np

SRC = "deployed_batch.csv" if os.path.exists("deployed_batch.csv") else "ab_gated_results.csv"
print("source:", SRC, "\n")

rows = [r for r in csv.DictReader(open(SRC)) if r["detected"] == "1"]
rp = np.array([float(r["rot_pnp"]) for r in rows])   # deg
ro = np.array([float(r["rot_out"]) for r in rows])
tp = np.array([float(r["tr_pnp"])  for r in rows])   # meters
to = np.array([float(r["tr_out"])  for r in rows])
n  = len(rows)

# thresholds as (deg, cm)
THRESH = [(1, 1), (2, 2), (5, 5), (10, 10)]

def joint_acc(rot_deg, tr_m, dth, tcm):
    ok = (rot_deg <= dth) & (tr_m <= tcm / 100.0)
    return 100.0 * ok.sum() / len(rot_deg)

def rot_only_acc(rot_deg, dth):
    return 100.0 * (rot_deg <= dth).sum() / len(rot_deg)

print(f"N = {n} frames\n")
print("JOINT accuracy (rotation AND translation within threshold)")
print(f"  {'threshold':<14}{'PnP only':>12}{'Gated d+ICP':>14}")
for dth, tcm in THRESH:
    a1 = joint_acc(rp, tp, dth, tcm)
    a2 = joint_acc(ro, to, dth, tcm)
    print(f"  {f'{dth} deg / {tcm} cm':<14}{a1:>11.1f}%{a2:>13.1f}%")

print("\nROTATION-only accuracy (rotation within threshold)")
print(f"  {'threshold':<14}{'PnP only':>12}{'Gated d+ICP':>14}")
for dth, _ in THRESH:
    a1 = rot_only_acc(rp, dth)
    a2 = rot_only_acc(ro, dth)
    print(f"  {f'{dth} deg':<14}{a1:>11.1f}%{a2:>13.1f}%")

print("\nMedians")
print(f"  rotation (deg):    PnP {np.median(rp):.2f}   gated {np.median(ro):.2f}")
print(f"  translation (cm):  PnP {100*np.median(tp):.2f}   gated {100*np.median(to):.2f}")

# tail breakdown Dr. Ma cares about
print("\nFailure tail (rotation)")
for th in (10, 90, 150):
    print(f"  > {th:>3} deg:   PnP {int((rp>th).sum()):>3}   gated {int((ro>th).sum()):>3}")
