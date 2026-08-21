"""eval_v2.py - evaluation harness consuming gates.json, alias.json, the
D435i noise model, and metrics.py. Replaces the metric/aggregation block of
the previous eval script and adds the internal ablation ladder:

  pnp    : PnP pose as-is
  gated  : single-hypothesis gated ICP (legacy behavior, new gate semantics)
  alias  : multi-hypothesis alias_hypothesis_refine (production entry point)

Dataset schema (frames.json, one dir):
{
 "frames": [
  {"id": 0,
   "depth": "depth_0000.npy" | "depth_0000.exr",   # meters; npy or EXR Z pass
   "K": [fx, fy, cx, cy], "W": 848, "H": 480,
   "T_gt": 4x4 row-major,                          # cam_T_obj
   "T_pnp": 4x4 (optional; else solved from keypoints_2d + kp3d.json),
   "bbox": [x1, y1, x2, y2],
   "keypoints_2d": {"name": [u, v, conf], ...}     # class-labeled
  }, ...]
}
kp3d.json next to it: {"name": [x, y, z], ...} in the object frame, meters.

Adapt the loader block (load_depth) to the lab GT schema if it differs; the
rest is schema-independent.

Usage:
  python eval_v2.py --data DIR --mesh model.ply --gates gates.json \
      --alias alias.json [--noise] [--modes pnp,gated,alias] --out results/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import numpy as np

from depth_v2 import (ModelContext, alias_hypothesis_refine, load_alias_json,
                      default_gates)
from d435i_noise import D435iSim, params_from_json, D435iParams
import metrics as M
import synth


# ------------------------------- depth loader ------------------------------ #
def load_depth(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    if path.endswith(".exr"):
        try:
            import depth as legacy
            return legacy.load_depth_exr(path)
        except Exception:
            pass
        try:
            import OpenEXR, Imath  # noqa: E401
            f = OpenEXR.InputFile(path)
            dw = f.header()["dataWindow"]
            W = dw.max.x - dw.min.x + 1
            H = dw.max.y - dw.min.y + 1
            ch = "Depth.V" if "Depth.V" in f.header()["channels"] else \
                list(f.header()["channels"].keys())[0]
            buf = f.channel(ch, Imath.PixelType(Imath.PixelType.FLOAT))
            return np.frombuffer(buf, np.float32).reshape(H, W).copy()
        except Exception:
            pass
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        import cv2
        d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if d is None:
            raise IOError(f"cannot read EXR {path}: provide depth.py "
                          "(load_depth_exr) or install OpenEXR")
        return (d[..., 0] if d.ndim == 3 else d).astype(np.float32)
    raise ValueError(f"unsupported depth format: {path}")


# ---------------------------------- run ------------------------------------ #
def run(data_dir, mesh_path, gates_path=None, alias_path=None, kp3d_path=None,
        modes=("pnp", "gated", "alias"), use_noise=False, noise_json=None,
        out_dir="eval_out", n_boot=5000, seed=0):
    meta = json.load(open(os.path.join(data_dir, "frames.json")))
    frames = meta["frames"]
    ctx = ModelContext(mesh_path)
    model_pts = np.asarray(ctx.model_pcd.points)
    gates = json.load(open(gates_path)) if gates_path else default_gates()
    aliases, _ = load_alias_json(alias_path) if alias_path else ([], None)
    kp3d_path = kp3d_path or os.path.join(data_dir, "kp3d.json")
    kp3d = json.load(open(kp3d_path)) if os.path.exists(kp3d_path) else None
    npar = params_from_json(json.load(open(noise_json))) if noise_json \
        else D435iParams()

    os.makedirs(out_dir, exist_ok=True)
    rows = []
    per_mode = {m: {"rot": [], "tn": [], "adds": [], "acc": [],
                    "alias_fix": []} for m in modes}
    for fr in frames:
        K = tuple(fr["K"])
        T_gt = np.asarray(fr["T_gt"], float)
        depth = load_depth(os.path.join(data_dir, fr["depth"]))
        if use_noise:
            npar_f = D435iParams(**{**npar.__dict__})
            npar_f.fx, npar_f.fy = K[0], K[1]
            depth = D435iSim(npar_f, seed=seed * 10007 + fr["id"],
                             cx=K[2], cy=K[3])(depth)
        det2d = {k: tuple(v) for k, v in fr.get("keypoints_2d", {}).items()}
        if "T_pnp" in fr:
            T_pnp = np.asarray(fr["T_pnp"], float)
        else:
            T_pnp = synth.solve_pnp(kp3d, det2d, K)
            if T_pnp is None:
                continue
        bbox = tuple(fr["bbox"])

        for mode in modes:
            if mode == "pnp":
                T, acc, hyp, amb, reason = T_pnp, False, 0, False, "pnp_only"
            else:
                al = aliases if mode == "alias" else ()
                r = alias_hypothesis_refine(depth, K, bbox, T_pnp, ctx,
                                            gates, aliases=al, det2d=det2d,
                                            kp3d=kp3d, seed=42)
                T, acc = r["T"], r["accepted"]
                hyp, amb, reason = r["hypothesis"], r["ambiguous"], r["reason"]
            rot = M.rotation_error_deg(T_gt[:3, :3], T[:3, :3])
            tn = M.translation_error_norm(T_gt[:3, 3], T[:3, 3])
            ad = M.adds_metric(model_pts, T_gt, T)
            per_mode[mode]["rot"].append(rot)
            per_mode[mode]["tn"].append(tn)
            per_mode[mode]["adds"].append(ad)
            per_mode[mode]["acc"].append(acc)
            per_mode[mode]["alias_fix"].append(int(hyp != 0))
            rows.append({"id": fr["id"], "mode": mode,
                         "rot_err_deg": round(rot, 3),
                         "t_err_norm": round(tn, 5),
                         "adds_m": round(ad, 5), "accepted": acc,
                         "hypothesis": hyp, "ambiguous": amb,
                         "reason": reason,
                         "flip_injected": fr.get("flip_injected", "")})

    csv_path = os.path.join(out_dir, "per_frame.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {"gates": gates_path or "default", "noise": bool(use_noise),
               "n_frames": len(frames), "modes": {}}
    for mode in modes:
        s = M.summarize(mode, per_mode[mode]["rot"], per_mode[mode]["tn"],
                        adds=per_mode[mode]["adds"], diam=ctx.diameter,
                        n_boot=n_boot, seed=seed)
        s["accept_rate"] = float(np.mean(per_mode[mode]["acc"]))
        s["alias_corrections"] = int(np.sum(per_mode[mode]["alias_fix"]))
        summary["modes"][mode] = s
    if "pnp" in modes:
        base = np.asarray(per_mode["pnp"]["rot"])
        for mode in modes:
            if mode == "pnp":
                continue
            summary["modes"][mode]["vs_pnp_rot"] = M.paired_bootstrap(
                np.asarray(per_mode[mode]["rot"]), base,
                n_boot=n_boot, seed=seed)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"{'mode':8s} {'meanR':>7s} {'medR':>7s} {'p90R':>7s} {'maxR':>7s} "
          f"{'>10deg':>6s} {'ADDS-AUC':>8s} {'acc':>5s}")
    for mode in modes:
        s = summary["modes"][mode]
        print(f"{mode:8s} {s['rot_mean_deg']:7.2f} {s['rot_median_deg']:7.2f} "
              f"{s['rot_p90_deg']:7.2f} {s['rot_max_deg']:7.2f} "
              f"{s['frames_gt_10deg']:6d} {s.get('adds_auc_0p1d', float('nan')):8.3f} "
              f"{s['accept_rate']:5.2f}")
        if "vs_pnp_rot" in s:
            v = s["vs_pnp_rot"]
            print(f"         vs pnp: dRot {v['mean_diff']:+.2f} deg "
                  f"[{v['ci_lo']:+.2f},{v['ci_hi']:+.2f}] p={v['p_value']:.4f}")
    print(f"wrote {csv_path} and summary.json")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--gates", default=None)
    ap.add_argument("--alias", default=None)
    ap.add_argument("--kp3d", default=None)
    ap.add_argument("--modes", default="pnp,gated,alias")
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--noise-json", default=None)
    ap.add_argument("--out", default="eval_out")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.data, a.mesh, gates_path=a.gates, alias_path=a.alias,
        kp3d_path=a.kp3d, modes=tuple(a.modes.split(",")),
        use_noise=a.noise, noise_json=a.noise_json, out_dir=a.out,
        n_boot=a.n_boot, seed=a.seed)


if __name__ == "__main__":
    main()
