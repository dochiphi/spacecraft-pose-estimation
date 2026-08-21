"""symmetry_scan.py - measure the object's rotational self-similarity and emit
the alias set used by gate calibration and multi-hypothesis refinement.

Method: sample the mesh surface, center at the centroid, rotate the sample by
candidate rotations, score one-sided chamfer distance (mean nearest-neighbor
distance into the unrotated sample) normalized by mesh diameter. Local minima
below threshold are symmetry aliases: the rotations at which PnP can flip and
single-view depth may not discriminate.

Modes:
  axes (default): scan 1-degree steps about the PCA principal axes plus the
                  model x/y/z axes (covers typical spacecraft symmetries).
  so3:            adds a coarse Fibonacci-axis sweep (15-degree steps) with
                  1-degree local refinement, for objects whose symmetry axis
                  is not principal.

Output JSON: centroid, diameter, sampling floor, aliases[{axis, angle_deg,
score, R}], min_alias_angle_deg.

Usage:
  python symmetry_scan.py model.ply --out alias.json [--mode axes|so3]
"""
from __future__ import annotations

import argparse
import json
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rsp


def _dedup_axes(axes, tol=0.995):
    out = []
    for a in axes:
        a = a / np.linalg.norm(a)
        if a[np.argmax(np.abs(a))] < 0:
            a = -a
        if all(abs(np.dot(a, b)) < tol for b in out):
            out.append(a)
    return out


def _scan_axis(pts, tree, axis, angles_deg, diam):
    scores = np.empty(len(angles_deg))
    for k, ang in enumerate(angles_deg):
        R = Rsp.from_rotvec(axis * np.radians(ang)).as_matrix()
        d, _ = tree.query(pts @ R.T, workers=-1)
        scores[k] = d.mean() / diam
    return scores


def _local_minima(angles, scores, thresh):
    idx = []
    n = len(scores)
    for i in range(n):
        lo = scores[(i - 1) % n]
        hi = scores[(i + 1) % n]
        if scores[i] <= lo and scores[i] <= hi and scores[i] < thresh:
            idx.append(i)
    # merge consecutive plateaus, keep the min of each cluster
    out = []
    used = np.zeros(n, bool)
    for i in idx:
        if used[i]:
            continue
        grp = [i]
        j = i
        while (j + 1) % n in idx and abs(angles[(j + 1) % n] - angles[j]) <= 2.0:
            j = (j + 1) % n
            grp.append(j)
            used[j] = True
        best = min(grp, key=lambda k: scores[k])
        out.append(best)
    return out


def scan_mesh(mesh_path_or_mesh, n_points=2500, step_deg=1.0, thresh=0.015,
              mode="axes", n_fib_axes=40, seed=0, min_angle_deg=8.0):
    if isinstance(mesh_path_or_mesh, str):
        mesh = o3d.io.read_triangle_mesh(mesh_path_or_mesh)
    else:
        mesh = mesh_path_or_mesh
    if len(mesh.vertices) == 0:
        raise ValueError("empty mesh")
    try:
        o3d.utility.random.seed(seed)
    except Exception:
        pass
    pcd = mesh.sample_points_uniformly(n_points)
    centroid = np.asarray(mesh.get_center(), float)
    pts = np.asarray(pcd.points) - centroid
    diam = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    tree = cKDTree(pts)
    d2, _ = tree.query(pts, k=2, workers=-1)
    floor = float(np.median(d2[:, 1]) / diam)
    eff_thresh = max(thresh, 3.0 * floor)

    cov = np.cov(pts.T)
    w, V = np.linalg.eigh(cov)
    axes = _dedup_axes(list(V.T[::-1]) + list(np.eye(3)))

    angles = np.arange(step_deg, 360.0, step_deg)
    found = []
    for ax in axes:
        sc = _scan_axis(pts, tree, ax, angles, diam)
        for i in _local_minima(angles, sc, eff_thresh):
            found.append((ax.copy(), float(angles[i]), float(sc[i])))

    if mode == "so3":
        gr = (1 + 5 ** 0.5) / 2
        for k in range(n_fib_axes):
            th = 2 * np.pi * k / gr
            zc = 1 - (2 * k + 1) / n_fib_axes
            r = np.sqrt(max(0.0, 1 - zc * zc))
            ax = np.array([r * np.cos(th), r * np.sin(th), zc])
            if any(abs(np.dot(ax, b)) > 0.99 for b in axes):
                continue
            coarse = np.arange(15.0, 360.0, 15.0)
            sc = _scan_axis(pts, tree, ax, coarse, diam)
            for i in np.where(sc < eff_thresh)[0]:
                fine = np.arange(max(step_deg, coarse[i] - 14),
                                 min(359.0, coarse[i] + 14) + 0.1, step_deg)
                sf = _scan_axis(pts, tree, ax, fine, diam)
                j = int(np.argmin(sf))
                if sf[j] < eff_thresh:
                    found.append((ax.copy(), float(fine[j]), float(sf[j])))

    # dedup by rotation-matrix proximity, keep best score. Trivial rotations
    # near 0 / 360 degrees always score low (small rotation => small chamfer)
    # but are not symmetries, so they are excluded by the angle floor.
    aliases = []
    for ax, ang, sc in sorted(found, key=lambda t: t[2]):
        if ang < min_angle_deg or ang > 360.0 - min_angle_deg:
            continue
        R = Rsp.from_rotvec(ax * np.radians(ang)).as_matrix()
        dup = False
        for a in aliases:
            c = (np.trace(np.asarray(a["R"]).T @ R) - 1) / 2
            if np.degrees(np.arccos(np.clip(c, -1, 1))) < 2.5:
                dup = True
                break
        if not dup:
            aliases.append({"axis": [float(x) for x in ax],
                            "angle_deg": ang, "score": sc,
                            "R": R.tolist()})
    aliases.sort(key=lambda a: a["angle_deg"])
    min_alias = min((a["angle_deg"] for a in aliases), default=None)
    return {"centroid": centroid.tolist(), "diameter": diam,
            "sampling_floor": floor, "threshold_used": eff_thresh,
            "aliases": aliases, "min_alias_angle_deg": min_alias,
            "params": {"n_points": n_points, "step_deg": step_deg,
                       "mode": mode, "seed": seed}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mesh")
    ap.add_argument("--out", default="alias.json")
    ap.add_argument("--mode", choices=["axes", "so3"], default="axes")
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--thresh", type=float, default=0.015)
    ap.add_argument("--min-angle", type=float, default=8.0,
                    help="ignore aliases below this angle (trivial rotations)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = scan_mesh(a.mesh, n_points=a.n, step_deg=a.step, thresh=a.thresh,
                    mode=a.mode, seed=a.seed, min_angle_deg=a.min_angle)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"diameter {res['diameter']:.4f} m | floor {res['sampling_floor']:.4f}"
          f" | threshold {res['threshold_used']:.4f}")
    if not res["aliases"]:
        print("no rotational aliases found above threshold")
    for al in res["aliases"]:
        ax = np.array(al["axis"])
        print(f"  alias {al['angle_deg']:7.1f} deg about "
              f"[{ax[0]:+.2f} {ax[1]:+.2f} {ax[2]:+.2f}]  score {al['score']:.4f}")
    print(f"min_alias_angle_deg = {res['min_alias_angle_deg']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
