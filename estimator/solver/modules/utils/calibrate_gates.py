"""calibrate_gates.py - derive deployable ICP gates for a NEW system
(mesh + intrinsics + sensor noise) without ground-truth flight data.

Honest scope: z limits and pose_move bounds have closed forms; fitness does
not (it depends on the correspondence distance tau, visible overlap, and
clutter), so fitness_min comes from a model-only Monte Carlo that needs no
ground truth: render M poses with the d435i noise model, register from
correct-basin inits and from alias inits, and place the threshold at the 5th
percentile of the correct-pose fitness distribution. The final word on a real
system remains a small 100-200 frame sweep with the lab A/B criterion
(maximize tail reduction, zero regressions); no formula replaces that.

Rules implemented:
  z_min = 1.1 * sensor MinZ
  z_max = min( noise limit  sqrt(g * h * f * B / sigma_d),
               density limit sqrt(valid_frac * A_proj * fx * fy / N_min),
               task limit )
     h  = disambiguating-feature depth relief (auto-estimated p90 local
          plane-fit residual, override with --h-relief)
     A_proj = mean projected area = surface_area / 4 (Cauchy, convex approx)
  tau = max(3 * sigma_z(z_max), finest ICP voxel)
  pose_move_min = median PnP rotation error under keypoint noise sigma_kp
  pose_move_max = alias_margin * (min_alias_angle / 2)
                  (margin 2/3 reproduces the validated 30 deg for a
                   90-degree alias set)

Usage:
  python calibrate_gates.py --mesh model.ply --alias alias.json \
      --kp3d kp3d.json --out gates.json
"""
from __future__ import annotations

import argparse
import json
import numpy as np
import cv2
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rsp

from depth_v2 import (ModelContext, render_depth, mesh_bbox_px,
                      bbox_to_cloud, icp_fine_fallback,
                      alias_pivot_transform, load_alias_json,
                      rotation_angle_between)
from d435i_noise import D435iParams, D435iSim, sigma_z, params_from_json


# ------------------------------ geometry terms ----------------------------- #
def estimate_relief(ctx: ModelContext, n=3000, sub=600, r_frac=0.05, seed=0):
    """p90 of local plane-fit residuals: proxy for the depth relief h of
    orientation-disambiguating surface features."""
    try:
        o3d.utility.random.seed(seed)
    except Exception:
        pass
    pts = np.asarray(ctx.mesh.sample_points_uniformly(n).points)
    tree = cKDTree(pts)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts), min(sub, len(pts)), replace=False)
    r = r_frac * ctx.diameter
    res = []
    for i in idx:
        nb = tree.query_ball_point(pts[i], r)
        if len(nb) < 8:
            continue
        Q = pts[nb] - pts[nb].mean(0)
        n_ = np.linalg.svd(Q, full_matrices=False)[2][-1]
        res.append(abs(np.dot(pts[i] - pts[nb].mean(0), n_)))
    return float(np.percentile(res, 90)) if res else 0.0


def z_limits(ctx, p: D435iParams, g, n_min, valid_frac, task_zmax, h=None):
    h = estimate_relief(ctx) if h is None else h
    zn = np.sqrt(g * h * p.fx * p.baseline_m / p.sigma_d_px) if h > 1e-4 \
        else float("inf")
    a_proj = ctx.mesh.get_surface_area() / 4.0
    zd = np.sqrt(valid_frac * a_proj * p.fx * p.fy / n_min)
    z_max = min(zn, zd, task_zmax, 0.9 * p.max_z)
    z_min = 1.1 * p.min_z
    return z_min, z_max, {"noise": zn if np.isfinite(zn) else None,
                          "density": zd, "task": task_zmax, "h_relief": h,
                          "A_proj": a_proj}


# ------------------------------ monte carlos ------------------------------- #
def _rand_pose(rng, z_lo, z_hi, off=0.05):
    T = np.eye(4)
    T[:3, :3] = Rsp.random(random_state=rng).as_matrix()
    z = rng.uniform(z_lo, z_hi)
    T[:3, 3] = [rng.uniform(-off, off) * z, rng.uniform(-off, off) * z, z]
    return T


def _perturb(T, rng, deg=(3.0, 8.0), t_frac=0.01):
    ang = np.radians(rng.uniform(*deg))
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    P = np.eye(4)
    P[:3, :3] = Rsp.from_rotvec(ax * ang).as_matrix()
    out = T @ P
    out[:3, 3] += rng.normal(0, t_frac * T[2, 3], 3)
    return out


def fitness_monte_carlo(ctx, aliases, K, W, H, noise: D435iParams, z_lo, z_hi,
                        tau, M=60, use_noise=True, seed=0, render_scale=1.0):
    """Register from correct and alias inits over M random poses.
    render_scale < 1 scales fx/fy/sigma_d/subpixel together so sigma_z is
    preserved (physics-invariant fast mode for smoke tests)."""
    rng = np.random.default_rng(seed)
    s = render_scale
    Ks = (K[0] * s, K[1] * s, K[2] * s, K[3] * s)
    Ws, Hs = int(round(W * s)), int(round(H * s))
    npar = D435iParams(**{**noise.__dict__})
    npar.fx *= s
    npar.fy *= s
    npar.sigma_d_px *= s
    npar.subpixel_px *= s
    hyp = [("correct", np.eye(4))] + \
          [(f"alias_{a['angle_deg']:.0f}",
            alias_pivot_transform(np.asarray(a["R"]), ctx.centroid))
           for a in aliases]
    fits = {name: [] for name, _ in hyp}
    skipped = 0
    for m in range(M):
        T_gt = _rand_pose(rng, z_lo, z_hi)
        d = render_depth(ctx, Ks, T_gt, Ws, Hs)
        if use_noise:
            d = D435iSim(npar, seed=seed * 1000 + m,
                         cx=Ks[2], cy=Ks[3])(d)
        bbox = mesh_bbox_px(ctx, Ks, T_gt, Ws, Hs)
        if bbox is None:
            skipped += 1
            continue
        scene = bbox_to_cloud(d, Ks, bbox, stride=max(1, int(round(2 * s))),
                              z_min=0.5 * z_lo, z_max=2.0 * z_hi)
        if len(scene.points) < 200:
            skipped += 1
            continue
        for name, A in hyp:
            T0 = _perturb(T_gt @ A, rng)
            _, fit = icp_fine_fallback(ctx, scene, T0, tau=tau,
                                       seed=42)
            fits[name].append(fit)
    return fits, skipped


def pnp_rotation_floor(kp3d: dict, K, W, H, sigma_kp, z_lo, z_hi,
                       n=200, seed=0):
    """Median / p90 PnP rotation error under keypoint pixel noise: the level
    below which an ICP 'correction' is indistinguishable from PnP noise."""
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = K
    Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    P = np.asarray(list(kp3d.values()), np.float32)
    errs = []
    tries = 0
    while len(errs) < n and tries < n * 10:
        tries += 1
        T = _rand_pose(rng, z_lo, z_hi)
        Pc = (T[:3, :3] @ P.T).T + T[:3, 3]
        vis = Pc[:, 2] > 1e-6
        u = fx * Pc[:, 0] / Pc[:, 2] + cx
        v = fy * Pc[:, 1] / Pc[:, 2] + cy
        vis &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if vis.sum() < 6:
            continue
        img = np.stack([u[vis], v[vis]], 1).astype(np.float32)
        img += rng.normal(0, sigma_kp, img.shape).astype(np.float32)
        ok, rvec, _ = cv2.solvePnP(P[vis], img, Km, None,
                                   flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        errs.append(rotation_angle_between(T[:3, :3],
                                           cv2.Rodrigues(rvec)[0]))
    e = np.asarray(errs)
    return {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
            "n": len(e)} if len(e) else None


# ---------------------------------- main ----------------------------------- #
def calibrate(mesh_path, alias_path, out_path, K, W, H, noise: D435iParams,
              kp3d_path=None, sigma_kp=2.0, g=0.25, n_min=1500,
              valid_frac=0.7, task_zmax=1.5, voxel_fine=0.004, M=60,
              use_noise=True, alias_margin=2.0 / 3.0, min_points=300,
              h_relief=None, render_scale=1.0, seed=0):
    ctx = ModelContext(mesh_path)
    aliases, _ = load_alias_json(alias_path)
    alias_full = json.load(open(alias_path))
    min_alias = alias_full.get("min_alias_angle_deg")

    z_min, z_max, zterms = z_limits(ctx, noise, g, n_min, valid_frac,
                                    task_zmax, h=h_relief)
    if z_min >= z_max:
        raise SystemExit(f"z_min {z_min:.3f} >= z_max {z_max:.3f}: "
                         "no operating range; relax N_min / task limit or "
                         "reduce sensor MinZ")
    tau = max(3.0 * float(sigma_z(z_max, noise)), voxel_fine)

    fits, skipped = fitness_monte_carlo(ctx, aliases, K, W, H, noise,
                                        z_min, z_max, tau, M=M,
                                        use_noise=use_noise, seed=seed,
                                        render_scale=render_scale)
    corr_all = np.asarray(fits.get("correct", []))
    alias_pool = np.concatenate([np.asarray(v) for k, v in fits.items()
                                 if k != "correct" and len(v)]) \
        if len(fits) > 1 else np.array([])
    # A correct-basin registration returning ~0 fitness is a zero-overlap
    # rendering/sparsity failure, not a representative correct-pose score; the
    # min_points gate handles those upstream, so they are excluded from the p5
    # (and reported as a failure fraction instead).
    fail_eps = 0.05
    corr = corr_all[corr_all > fail_eps]
    n_fail = int((corr_all <= fail_eps).sum())
    if corr.size < 5:
        raise SystemExit(f"only {corr.size} non-degenerate correct "
                         f"registrations ({n_fail} failed of {corr_all.size}); "
                         "increase M or check mesh/intrinsics/noise inputs")
    fitness_min = float(np.percentile(corr, 5))
    fstats = {"correct_p5": fitness_min,
              "correct_p50": float(np.median(corr)),
              "alias_p50": float(np.median(alias_pool[alias_pool > fail_eps]))
              if (alias_pool > fail_eps).any() else None,
              "alias_p95": float(np.percentile(alias_pool[alias_pool > fail_eps],
                                               95))
              if (alias_pool > fail_eps).any() else None,
              "n_correct": int(corr.size), "n_alias": int(alias_pool.size),
              "correct_fail_frac": round(n_fail / max(corr_all.size, 1), 3),
              "skipped_poses": skipped}

    if kp3d_path:
        kp3d = json.load(open(kp3d_path))
        pnp = pnp_rotation_floor(kp3d, K, W, H, sigma_kp, z_min, z_max,
                                 seed=seed)
        pose_move_min = round(pnp["median"], 1) if pnp else 5.0
        pmin_src = "pnp_monte_carlo" if pnp else "default"
    else:
        pnp, pose_move_min, pmin_src = None, 5.0, "default"

    if min_alias:
        pose_move_max = round(alias_margin * min_alias / 2.0, 1)
        pmax_src = "alias_scan"
    else:
        pose_move_max, pmax_src = 30.0, "default_no_alias_found"
    if pose_move_max <= pose_move_min + 1.0:
        pose_move_max = pose_move_min + 5.0
        pmax_src += "_widened"

    gates = {"z_min": round(z_min, 4), "z_max": round(z_max, 4),
             "z_max_terms": {k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in zterms.items()},
             "tau_m": round(tau, 5), "fitness_min": round(fitness_min, 3),
             "fitness_stats": fstats,
             "pose_move_min_deg": pose_move_min,
             "pose_move_max_deg": pose_move_max,
             "pose_move_sources": {"min": pmin_src, "max": pmax_src,
                                   "pnp_mc": pnp},
             "min_points": min_points,
             "min_alias_angle_deg": min_alias,
             "alias_source": alias_path,
             "noise_params": noise.__dict__,
             "calibration": {"M": M, "use_noise": use_noise,
                             "render_scale": render_scale, "seed": seed,
                             "g": g, "n_min": n_min,
                             "valid_frac": valid_frac,
                             "sigma_kp_px": sigma_kp}}
    with open(out_path, "w") as f:
        json.dump(gates, f, indent=1)
    return gates


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--out", default="gates.json")
    ap.add_argument("--K", default="447,447,423.5,239.5",
                    help="fx,fy,cx,cy (default 848x480 D435i)")
    ap.add_argument("--wh", default="848,480")
    ap.add_argument("--noise-json", default=None)
    ap.add_argument("--kp3d", default=None)
    ap.add_argument("--sigma-kp", type=float, default=2.0)
    ap.add_argument("--g", type=float, default=0.25)
    ap.add_argument("--n-min", type=int, default=1500)
    ap.add_argument("--valid-frac", type=float, default=0.7)
    ap.add_argument("--task-zmax", type=float, default=1.5)
    ap.add_argument("--voxel-fine", type=float, default=0.004)
    ap.add_argument("--h-relief", type=float, default=None)
    ap.add_argument("--M", type=int, default=60)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--render-scale", type=float, default=1.0)
    ap.add_argument("--min-points", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    K = tuple(float(x) for x in a.K.split(","))
    W, H = (int(x) for x in a.wh.split(","))
    noise = params_from_json(json.load(open(a.noise_json))) \
        if a.noise_json else D435iParams()
    g = calibrate(a.mesh, a.alias, a.out, K, W, H, noise,
                  kp3d_path=a.kp3d, sigma_kp=a.sigma_kp, g=a.g,
                  n_min=a.n_min, valid_frac=a.valid_frac,
                  task_zmax=a.task_zmax, voxel_fine=a.voxel_fine, M=a.M,
                  use_noise=not a.no_noise, render_scale=a.render_scale,
                  min_points=a.min_points, h_relief=a.h_relief, seed=a.seed)
    print(json.dumps({k: g[k] for k in
                      ("z_min", "z_max", "tau_m", "fitness_min",
                       "pose_move_min_deg", "pose_move_max_deg")}, indent=1))
    print(f"fitness correct p5/p50 = {g['fitness_stats']['correct_p5']:.3f}/"
          f"{g['fitness_stats']['correct_p50']:.3f} | alias p95 = "
          f"{g['fitness_stats']['alias_p95']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
