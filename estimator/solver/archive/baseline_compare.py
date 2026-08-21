"""
Baseline report: PnP-only (current pose.py logic) vs gated depth+ICP.

Reads ab_gated_results.csv (already contains both: rot_pnp/tr_pnp is the
PnP-only baseline that matches pose.py; rot_out/tr_out is the gated result).
Writes a clean baseline CSV and prints a side-by-side comparison.

Run:  python3 baseline_compare.py
"""
import csv
import numpy as np

SRC = "ab_gated_results.csv"
BASELINE_OUT = "baseline_pnp_only.csv"

rows = [r for r in csv.DictReader(open(SRC)) if r["detected"] == "1"]

# --- save the standalone PnP-only baseline (what current pose.py produces) ---
with open(BASELINE_OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["frame", "rot_pnp", "tr_pnp"])
    w.writeheader()
    for r in rows:
        w.writerow({"frame": r["frame"], "rot_pnp": r["rot_pnp"], "tr_pnp": r["tr_pnp"]})
print("wrote", BASELINE_OUT)

rp = np.array([float(r["rot_pnp"]) for r in rows])
ro = np.array([float(r["rot_out"]) for r in rows])
tp = np.array([float(r["tr_pnp"])  for r in rows])
to = np.array([float(r["tr_out"])  for r in rows])
used = sum(int(r["used_icp"]) for r in rows)

def line(tag, a):
    return (f"  {tag:14s} mean {a.mean():.3f}  median {np.median(a):.3f}  "
            f"p95 {np.percentile(a,95):.3f}  max {a.max():.3f}")

print(f"\nframes scored: {len(rows)}   (ICP accepted on {used})")
print("\n=== ROTATION error (deg) ===")
print(line("PnP-only", rp))
print(line("Gated ICP", ro))
print(f"  >10deg:  PnP {(rp>10).sum()}  ->  Gated {(ro>10).sum()}")
print(f"  >5deg :  PnP {(rp>5).sum()}  ->  Gated {(ro>5).sum()}")

print("\n=== TRANSLATION error (m) ===")
print(line("PnP-only", tp))
print(line("Gated ICP", to))

print("\n=== per-frame deltas (rotation) ===")
print(f"  improved {(ro<rp-1e-6).sum()}  unchanged {(np.abs(ro-rp)<1e-6).sum()}"
      f"  worsened {(ro>rp+1e-6).sum()}")
