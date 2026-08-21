"""synth.py - synthetic box scenes for self-tests and smoke tests.

Not an evaluation dataset. It exists so every module in this package can be
executed end-to-end without lab data: a 0.12 x 0.12 x 0.24 m box (square
cross-section, so true aliases are 90/180/270 about the long axis and 180
about the short axes), rendered depth via the package's raycaster, corner
keypoints with pixel noise, PnP poses from OpenCV, and optional injected
180-degree PnP flips that alias_hypothesis_refine must recover from.
"""
from __future__ import annotations

import json
import os
import numpy as np
import cv2
import open3d as o3d
from scipy.spatial.transform import Rotation as Rsp

from depth_v2 import ModelContext, render_depth, mesh_bbox_px, \
    alias_pivot_transform

BOX_EXTENT = (0.12, 0.12, 0.24)
DEFAULT_K = (447.0, 447.0, 211.5, 119.5)   # 424x240 render (half 848x480)
DEFAULT_WH = (424, 240)


def make_box_ctx(n_model_points=1500):
    m = o3d.geometry.TriangleMesh.create_box(*BOX_EXTENT)
    m.translate(-np.asarray(m.get_center()))
    m.compute_vertex_normals()
    ctx = ModelContext(m, n_model_points=n_model_points)
    corners = np.asarray(m.vertices)
    kp3d = {f"k{i}": corners[i].tolist() for i in range(len(corners))}
    return ctx, kp3d


def random_pose(rng, z_range=(0.35, 0.55), off_frac=0.05):
    R = Rsp.random(random_state=rng).as_matrix()
    z = rng.uniform(*z_range)
    t = np.array([rng.uniform(-off_frac, off_frac) * z,
                  rng.uniform(-off_frac, off_frac) * z, z])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def detect_keypoints(ctx, kp3d, K, T_gt, W, H, rng, sigma_px=1.5,
                     conf=0.95):
    fx, fy, cx, cy = K
    det = {}
    for name, p in kp3d.items():
        pc = T_gt[:3, :3] @ np.asarray(p) + T_gt[:3, 3]
        if pc[2] <= 1e-6:
            continue
        u = fx * pc[0] / pc[2] + cx + rng.normal(0, sigma_px)
        v = fy * pc[1] / pc[2] + cy + rng.normal(0, sigma_px)
        if 0 <= u < W and 0 <= v < H:
            det[name] = (float(u), float(v), conf)
    return det


def solve_pnp(kp3d, det2d, K):
    names = [n for n in det2d if n in kp3d]
    if len(names) < 6:
        return None
    obj = np.asarray([kp3d[n] for n in names], np.float32)
    img = np.asarray([det2d[n][:2] for n in names], np.float32)
    fx, fy, cx, cy = K
    Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, Km, None,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T


def make_frame(ctx, kp3d, rng, K=DEFAULT_K, WH=DEFAULT_WH,
               z_range=(0.35, 0.55), flip=False, kp_sigma_px=1.5,
               pnp_perturb_deg=(3.0, 8.0)):
    W, H = WH
    for _ in range(50):
        T_gt = random_pose(rng, z_range)
        bbox = mesh_bbox_px(ctx, K, T_gt, W, H)
        det = detect_keypoints(ctx, kp3d, K, T_gt, W, H, rng, kp_sigma_px)
        if bbox is not None and len(det) >= 6:
            break
    depth = render_depth(ctx, K, T_gt, W, H)
    if flip:
        # simulate an alias PnP solution: 180 about the object z axis
        A = alias_pivot_transform(
            Rsp.from_rotvec([0, 0, np.pi]).as_matrix(), ctx.centroid)
        T_pnp = T_gt @ A
        ang = np.radians(rng.uniform(*pnp_perturb_deg))
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        P = np.eye(4)
        P[:3, :3] = Rsp.from_rotvec(ax * ang).as_matrix()
        T_pnp = T_pnp @ P
        T_pnp[:3, 3] += rng.normal(0, 0.01 * T_gt[2, 3], 3)
    else:
        T_pnp = solve_pnp(kp3d, det, K)
        if T_pnp is None:
            T_pnp = T_gt.copy()
    return {"T_gt": T_gt, "T_pnp": T_pnp, "depth": depth, "bbox": bbox,
            "det2d": det, "K": K, "WH": WH, "flip": bool(flip)}


def make_dataset(out_dir, n=10, flip_frac=0.4, seed=0, **kw):
    """Write frames.json + depth .npy files in the eval_v2 schema."""
    os.makedirs(out_dir, exist_ok=True)
    ctx, kp3d = make_box_ctx()
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        fr = make_frame(ctx, kp3d, rng, flip=(rng.random() < flip_frac), **kw)
        dp = os.path.join(out_dir, f"depth_{i:04d}.npy")
        np.save(dp, fr["depth"])
        frames.append({"id": i, "depth": os.path.basename(dp),
                       "K": list(fr["K"]), "W": fr["WH"][0], "H": fr["WH"][1],
                       "T_gt": fr["T_gt"].tolist(),
                       "T_pnp": fr["T_pnp"].tolist(),
                       "bbox": list(fr["bbox"]),
                       "keypoints_2d": {k: list(v)
                                        for k, v in fr["det2d"].items()},
                       "flip_injected": fr["flip"]})
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump({"frames": frames}, f, indent=1)
    with open(os.path.join(out_dir, "kp3d.json"), "w") as f:
        json.dump(kp3d, f, indent=1)
    return out_dir
