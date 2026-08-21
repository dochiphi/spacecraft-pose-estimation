"""profile_depth_branch.py - per-stage timing of the FULL depth branch, not
ICP alone. The branch is CPU-bound (pip Open3D ICP, DBSCAN and normal
estimation run on CPU); the GPU carries YOLO only, so Jetson extrapolation is
a CPU single-thread ratio, roughly 2.5-4x slower on the Orin Nano A78AE cores,
with CPU and GPU sharing the 8 GB there.

Stages timed per frame:
  load        depth file read (EVALUATION-ONLY cost: at deployment the camera
              stream replaces it; excluded from the runtime budget line)
  noise       optional D435i degradation (synthetic eval only)
  crop_bp     bbox crop + backprojection (no clustering)
  dbscan      DBSCAN largest-cluster isolation
  hpr         model hidden-point removal at T_init
  icp_down / icp_normals / icp_iter   per coarse-to-fine level, summed
              (normal estimation broken out because it is the classic hidden
              cost)

Method: 10-frame warmup discarded, frames looped --reps times shuffled,
perf_counter_ns, p50/p90/p99/max reported per stage (never means alone), RSS
delta via psutil and peak via ru_maxrss, covariates (point counts, z) logged
per frame to CSV. --cores N pins affinity and caps BLAS/OMP threads to mimic
the Jetson core budget; real Jetson numbers come in Build 3 under MAXN +
jetson_clocks with tegrastats.

Usage:
  python profile_depth_branch.py --synth 20 --reps 5 --budget-ms 100
  python profile_depth_branch.py --frames DIR --gates gates.json ...
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import time
import numpy as np


def _pin(cores: int):
    os.environ["OMP_NUM_THREADS"] = str(cores)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cores)
    try:
        os.sched_setaffinity(0, set(range(cores)))
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", default=None,
                    help="dataset dir with frames.json (eval_v2 schema)")
    ap.add_argument("--synth", type=int, default=0,
                    help="generate N synthetic frames instead")
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--gates", default=None)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--cores", type=int, default=0)
    ap.add_argument("--budget-ms", type=float, default=100.0,
                    help="per-frame budget (default 10 Hz close-range servo)")
    ap.add_argument("--out", default="profile_out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cores:
        _pin(a.cores)

    # imports after pinning so thread caps take effect
    import psutil
    from depth_v2 import (ModelContext, bbox_to_cloud, model_visible_cloud,
                          _icp_levels, default_gates)
    from d435i_noise import D435iSim, D435iParams
    import synth

    os.makedirs(a.out, exist_ok=True)
    if a.synth:
        data_dir = os.path.join(a.out, "synth_frames")
        synth.make_dataset(data_dir, n=a.synth, flip_frac=0.0, seed=a.seed)
        mesh_ctx, _ = synth.make_box_ctx()
    else:
        if not (a.frames and a.mesh):
            ap.error("--frames and --mesh required unless --synth")
        data_dir = a.frames
        mesh_ctx = ModelContext(a.mesh)
    frames = json.load(open(os.path.join(data_dir, "frames.json")))["frames"]
    gates = json.load(open(a.gates)) if a.gates else default_gates()
    tau = gates.get("tau_m", 0.010)

    stages = ["load", "noise", "crop_bp", "dbscan", "hpr",
              "icp_down", "icp_normals", "icp_iter", "branch_total"]
    rec = {s: [] for s in stages}
    cov = []
    proc = psutil.Process()
    rss0 = proc.memory_info().rss

    rng = np.random.default_rng(a.seed)
    order = []
    for _ in range(a.reps):
        idx = np.arange(len(frames))
        rng.shuffle(idx)
        order.extend(idx.tolist())
    order = list(range(min(a.warmup, len(frames)))) + order  # warmup prefix

    for n_done, fi in enumerate(order):
        fr = frames[fi]
        K = tuple(fr["K"])
        bbox = tuple(fr["bbox"])
        T_pnp = np.asarray(fr.get("T_pnp", fr["T_gt"]), float)
        path = os.path.join(data_dir, fr["depth"])
        t = {}
        t0 = time.perf_counter_ns()
        depth = np.load(path).astype(np.float32) if path.endswith(".npy") \
            else __import__("eval_v2").load_depth(path)
        t["load"] = time.perf_counter_ns() - t0
        if a.noise:
            p = D435iParams()
            p.fx, p.fy = K[0], K[1]
            t0 = time.perf_counter_ns()
            depth = D435iSim(p, seed=fi, cx=K[2], cy=K[3])(depth)
            t["noise"] = time.perf_counter_ns() - t0
        else:
            t["noise"] = 0
        tb0 = time.perf_counter_ns()
        t0 = time.perf_counter_ns()
        pcd_raw = bbox_to_cloud(depth, K, bbox, stride=2, run_dbscan=False)
        t["crop_bp"] = time.perf_counter_ns() - t0
        t0 = time.perf_counter_ns()
        pcd = bbox_to_cloud(depth, K, bbox, stride=2, run_dbscan=True)
        t["dbscan"] = (time.perf_counter_ns() - t0) - t["crop_bp"]
        t0 = time.perf_counter_ns()
        vis = model_visible_cloud(mesh_ctx, T_pnp)
        t["hpr"] = time.perf_counter_ns() - t0
        timings = {}
        _icp_levels(mesh_ctx, pcd, T_pnp, tau, levels=(4.0, 2.0, 1.0),
                    iters=(30, 20, 15), timings=timings)
        t["icp_down"] = int(sum(l["down_s"] for l in
                                timings.get("levels", [])) * 1e9)
        t["icp_normals"] = int(sum(l["normals_s"] for l in
                                   timings.get("levels", [])) * 1e9)
        t["icp_iter"] = int(sum(l["icp_s"] for l in
                                timings.get("levels", [])) * 1e9)
        t["branch_total"] = time.perf_counter_ns() - tb0
        if n_done < a.warmup:
            continue
        for s in stages:
            rec[s].append(t[s] / 1e6)  # ms
        cov.append({"frame": int(fr["id"]), "z": float(T_pnp[2, 3]),
                    "n_raw": len(pcd_raw.points), "n_cluster": len(pcd.points),
                    "n_model_vis": len(vis.points),
                    **{s: round(t[s] / 1e6, 3) for s in stages}})

    rss1 = proc.memory_info().rss
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    with open(os.path.join(a.out, "per_frame_timing.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cov[0].keys()))
        w.writeheader()
        w.writerows(cov)

    print(f"{'stage':12s} {'p50':>8s} {'p90':>8s} {'p99':>8s} {'max':>8s}  (ms)")
    table = {}
    for s in stages:
        v = np.asarray(rec[s])
        if not v.size:
            continue
        row = [np.percentile(v, 50), np.percentile(v, 90),
               np.percentile(v, 99), v.max()]
        table[s] = [round(x, 3) for x in row]
        print(f"{s:12s} {row[0]:8.2f} {row[1]:8.2f} {row[2]:8.2f} {row[3]:8.2f}")
    bt = np.asarray(rec["branch_total"])
    print(f"\nruntime branch p50 = {np.percentile(bt, 50):.1f} ms "
          f"(budget {a.budget_ms:.0f} ms, load excluded: eval-only); "
          f"Jetson CPU extrapolation x2.5-4 => "
          f"{np.percentile(bt, 50) * 2.5:.0f}-{np.percentile(bt, 50) * 4:.0f} ms")
    print(f"RSS delta {(rss1 - rss0) / 1e6:.1f} MB | peak {peak:.1f} MB")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"percentiles_ms": table, "budget_ms": a.budget_ms,
                   "rss_delta_mb": (rss1 - rss0) / 1e6, "peak_mb": peak,
                   "n_timed": len(bt), "reps": a.reps, "cores": a.cores},
                  f, indent=1)
    print(f"wrote {a.out}/per_frame_timing.csv and summary.json")


if __name__ == "__main__":
    main()
