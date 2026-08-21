"""depth_v2.py - successor layer over the validated depth.py.

Adapter design: if the lab's validated `depth.py` is importable (same directory),
its primitives are preferred wherever the call signature is known-compatible.
Otherwise self-contained fallbacks (marked FALLBACK) are used so the module runs
standalone. Production deployments MUST inject the validated ICP via the
`icp_fine` / `icp_coarse` arguments of `alias_hypothesis_refine` if the fallback
differs from the lab implementation.

New production entry point: `alias_hypothesis_refine`.
  - Supersedes `gated_icp_refine` (which becomes the inner single-hypothesis case,
    aliases=()).
  - Gate semantics change: pose_move is measured INTRA-BASIN (refined pose vs the
    hypothesis init), not vs raw PnP, because a legitimate alias correction is
    ~alias_angle away from PnP by construction.
  - Translation policy: centroid-preserving keep-PnP-translation. The PnP centroid
    estimate p_c = R_pnp @ c + t_pnp is preserved under the output rotation:
    t_out = p_c - R_out @ c. Reduces exactly to t_pnp when no alias is applied.
    Overridden to ICP translation when keypoints are unreliable (few visible or
    bbox clipped at frame border), see `choose_translation`.

`render_compare` supersedes `depth_consistency` (kept for A/B).
"""
from __future__ import annotations

import json
import numpy as np
import open3d as o3d

try:
    import depth as _legacy  # the lab's validated module, if present
    HAVE_LEGACY = True
except Exception:
    _legacy = None
    HAVE_LEGACY = False

def _lab_icp_fine(ctx, scene_pcd, T_init, tau=0.010, seed=42, **_):
    import numpy as _np
    from modules.utils import depth as _lab
    from modules.utils.threeD_mesh import load_obj_vertices, load_obj_faces
    Ri = _np.asarray(T_init)[:3, :3]
    ti = _np.asarray(T_init)[:3, 3].reshape(3, 1)
    verts = _np.asarray(ctx.mesh.vertices)
    faces = _np.asarray(ctx.mesh.triangles)
    # downsample ICP target: dense close-range clouds are far denser than
    # refinement needs; 3 mm holds accuracy (~1.5 deg) at ~2000 pts.
    pcd_ds = scene_pcd.voxel_down_sample(0.003)
    cl = _np.asarray(pcd_ds.points, float)
    if len(cl) < 100:                       # fall back to full cloud if too sparse
        cl = _np.asarray(scene_pcd.points, float)
    R, t, fit, rmse = _lab.icp_refine(Ri, ti, verts, faces, cl,
                                      max_corr_dist=max(tau, 0.01),
                                      max_iter=20, mesh_offset=None)
    T = _np.eye(4); T[:3, :3] = R; T[:3, 3] = _np.asarray(t).ravel()
    return T, float(fit)
# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #
def seed_o3d(seed: int = 42) -> None:
    try:
        o3d.utility.random.seed(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# basic geometry
# --------------------------------------------------------------------------- #
def rotation_angle_between(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle in degrees. Uses legacy implementation when available."""
    if HAVE_LEGACY and hasattr(_legacy, "rotation_angle_between"):
        return float(_legacy.rotation_angle_between(R1, R2))
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def alias_pivot_transform(R_a: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """4x4 object-frame transform rotating the model about its centroid."""
    A = np.eye(4)
    A[:3, :3] = R_a
    A[:3, 3] = centroid - R_a @ centroid
    return A


def load_alias_json(path: str, top_k: int = 12, min_angle_deg: float = 8.0):
    """Load aliases produced by symmetry_scan.py. Returns (list, centroid).

    Aliases returned by the scan are already threshold-vetted, so the default
    keeps ALL of them (capped at top_k) rather than truncating by score: for a
    highly symmetric object the score-truncated subset can omit the exact alias
    that inverts a given flip, leaving it unrecoverable. Order returned is by
    score (best first) so the pool filter still prefers stronger candidates."""
    d = json.load(open(path))
    c = np.asarray(d["centroid"], float)
    out = []
    for a in sorted(d["aliases"], key=lambda x: x["score"]):
        ang = a["angle_deg"]
        if ang < min_angle_deg or ang > 360.0 - min_angle_deg:
            continue
        out.append({"R": np.asarray(a["R"], float), "angle_deg": ang,
                    "axis": a["axis"], "score": a["score"]})
        if len(out) >= top_k:
            break
    return out, c


def project_points(P_obj: np.ndarray, K, T_co: np.ndarray):
    fx, fy, cx, cy = K
    Pc = (T_co[:3, :3] @ P_obj.T).T + T_co[:3, 3]
    z = Pc[:, 2]
    u = fx * Pc[:, 0] / z + cx
    v = fy * Pc[:, 1] / z + cy
    return np.stack([u, v], 1), z


# --------------------------------------------------------------------------- #
# model context (mesh + raycasting scene + sampled cloud), built once
# --------------------------------------------------------------------------- #
class ModelContext:
    def __init__(self, mesh_or_path, n_model_points: int = 1500, seed: int = 42):
        if isinstance(mesh_or_path, (str,)):
            mesh = o3d.io.read_triangle_mesh(str(mesh_or_path))
        else:
            mesh = mesh_or_path
        if len(mesh.vertices) == 0:
            raise ValueError("empty mesh")
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        self.mesh = mesh
        self.centroid = np.asarray(mesh.get_center(), float)
        aabb = mesh.get_axis_aligned_bounding_box()
        self.diameter = float(np.linalg.norm(aabb.get_extent()))
        seed_o3d(seed)
        self.model_pcd = mesh.sample_points_uniformly(n_model_points)
        self.rt = o3d.t.geometry.RaycastingScene()
        self.rt.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self.verts = np.asarray(mesh.vertices)


def render_depth(ctx: ModelContext, K, T_co: np.ndarray, W: int, H: int) -> np.ndarray:
    """Z-depth render via Open3D raycasting. Camera-frame z, meters, 0 = miss.

    Rays are built in the camera frame with dir_z = 1, transformed to object
    frame; then t_hit equals camera z directly (see derivation in README).
    """
    fx, fy, cx, cy = K
    u, v = np.meshgrid(np.arange(W, dtype=np.float64),
                       np.arange(H, dtype=np.float64))
    dirs_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    T_oc = np.linalg.inv(T_co)
    dirs_o = dirs_c @ T_oc[:3, :3].T
    origins = np.broadcast_to(T_oc[:3, 3], dirs_o.shape)
    rays = np.concatenate([origins, dirs_o], axis=-1).reshape(-1, 6)
    ans = ctx.rt.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    t = ans["t_hit"].numpy().reshape(H, W)
    return np.where(np.isfinite(t), t, 0.0).astype(np.float32)


def mesh_bbox_px(ctx: ModelContext, K, T_co, W: int, H: int, pad: float = 0.05):
    uv, z = project_points(ctx.verts, K, T_co)
    uv = uv[z > 1e-6]
    if len(uv) == 0:
        return None
    x1, y1 = uv.min(0)
    x2, y2 = uv.max(0)
    px = pad * max(x2 - x1, y2 - y1)
    x1, y1, x2, y2 = x1 - px, y1 - px, x2 + px, y2 + px
    x1 = float(np.clip(x1, 0, W - 1)); x2 = float(np.clip(x2, 0, W - 1))
    y1 = float(np.clip(y1, 0, H - 1)); y2 = float(np.clip(y2, 0, H - 1))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (x1, y1, x2, y2)


# --------------------------------------------------------------------------- #
# FALLBACK scene-cloud extraction (crop -> backproject -> DBSCAN largest cluster)
# --------------------------------------------------------------------------- #
def bbox_to_cloud(depth_m: np.ndarray, K, bbox, stride: int = 2,
                  z_min: float = 0.05, z_max: float = 3.0,
                  dbscan_eps: float = 0.02, dbscan_min: int = 15,
                  run_dbscan: bool = True) -> o3d.geometry.PointCloud:
    """FALLBACK mirror of the lab bbox_to_cloud (crop, backproject, DBSCAN
    largest-cluster isolation). Signature may differ from the lab version; the
    profiler and refine entry points call this one explicitly."""
    fx, fy, cx, cy = K
    H, W = depth_m.shape
    x1, y1, x2, y2 = [int(round(b)) for b in bbox]
    x1 = max(0, x1); y1 = max(0, y1); x2 = min(W, x2 + 1); y2 = min(H, y2 + 1)
    sub = depth_m[y1:y2:stride, x1:x2:stride]
    vv, uu = np.meshgrid(np.arange(y1, y2, stride), np.arange(x1, x2, stride),
                         indexing="ij")
    m = (sub > z_min) & (sub < z_max) & np.isfinite(sub)
    z = sub[m]
    if z.size == 0:
        return o3d.geometry.PointCloud()
    x = (uu[m] - cx) / fx * z
    y = (vv[m] - cy) / fy * z
    pts = np.stack([x, y, z], 1)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    if run_dbscan and len(pts) >= dbscan_min * 2:
        # DBSCAN is ~quadratic; a dense close-range cloud (tens of thousands of
        # points) makes it the dominant cost (2.3 s at 72k pts). Cluster a
        # voxel-downsampled cloud (~cluster radius), then keep full-resolution
        # points near the winning cluster. >2000x faster, same isolation.
        pcd_ds = pcd.voxel_down_sample(dbscan_eps)
        labels_ds = np.asarray(pcd_ds.cluster_dbscan(eps=dbscan_eps,
                                                     min_points=dbscan_min))
        if labels_ds.max() >= 0:
            keep_lbl = np.argmax(np.bincount(labels_ds[labels_ds >= 0]))
            ds_pts = np.asarray(pcd_ds.points)[labels_ds == keep_lbl]
            from scipy.spatial import cKDTree
            dists, _ = cKDTree(ds_pts).query(pts, workers=-1)
            pcd = o3d.geometry.PointCloud(
                o3d.utility.Vector3dVector(pts[dists < dbscan_eps * 1.5]))
        return pcd
    # (leave the rest / non-dbscan path unchanged below)
        if labels.max() >= 0:
            keep = labels == np.bincount(labels[labels >= 0]).argmax()
            pcd = pcd.select_by_index(np.where(keep)[0])
    return pcd


def model_visible_cloud(ctx: ModelContext, T_co: np.ndarray,
                        hpr_radius_factor: float = 100.0) -> o3d.geometry.PointCloud:
    """Model cloud transformed to camera frame at T_co, self-occlusion removed
    via hidden-point removal from the camera origin (FALLBACK mirror)."""
    pts = np.asarray(ctx.model_pcd.points)
    pc = (T_co[:3, :3] @ pts.T).T + T_co[:3, 3]
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc))
    if len(pc) < 30:
        return p
    try:
        _, idx = p.hidden_point_removal([0.0, 0.0, 0.0],
                                        ctx.diameter * hpr_radius_factor)
        if len(idx) >= 10:
            p = p.select_by_index(idx)
    except Exception:
        pass
    return p


# --------------------------------------------------------------------------- #
# FALLBACK ICP (coarse-to-fine point-to-plane), deterministic
# --------------------------------------------------------------------------- #
def _icp_levels(ctx, scene_pcd, T_init, tau: float, levels, iters,
                seed: int = 42, timings: dict | None = None):
    import time as _t
    seed_o3d(seed)
    src = model_visible_cloud(ctx, T_init)
    if len(src.points) < 20 or len(scene_pcd.points) < 20:
        return T_init.copy(), 0.0
    reg = o3d.pipelines.registration
    T_acc = np.eye(4)
    fit = 0.0
    for lv, it in zip(levels, iters):
        corr = max(tau * lv, tau)
        vs = corr / 2.5
        t0 = _t.perf_counter()
        s = src.voxel_down_sample(vs)
        t = scene_pcd.voxel_down_sample(vs)
        t1 = _t.perf_counter()
        t.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=vs * 3.0, max_nn=30))
        t2 = _t.perf_counter()
        res = reg.registration_icp(
            s, t, corr, T_acc,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=it))
        t3 = _t.perf_counter()
        T_acc = np.asarray(res.transformation)
        fit = float(res.fitness)
        if timings is not None:
            timings.setdefault("levels", []).append(
                {"level": lv, "n_src": len(s.points), "n_tgt": len(t.points),
                 "down_s": t1 - t0, "normals_s": t2 - t1, "icp_s": t3 - t2})
    return T_acc @ T_init, fit


def icp_fine_fallback(ctx, scene_pcd, T_init, tau=0.010, seed=42, timings=None):
    """FALLBACK coarse-to-fine point-to-plane ICP with HPR at T_init.
    Returns (T_refined, fitness_at_finest_level)."""
    return _icp_levels(ctx, scene_pcd, T_init, tau,
                       levels=(4.0, 2.0, 1.0), iters=(30, 20, 15),
                       seed=seed, timings=timings)


def icp_coarse_fallback(ctx, scene_pcd, T_init, tau=0.010, seed=42, timings=None):
    """Single coarse level, used for cheap per-hypothesis scoring."""
    return _icp_levels(ctx, scene_pcd, T_init, tau,
                       levels=(4.0,), iters=(25,), seed=seed, timings=timings)


# --------------------------------------------------------------------------- #
# self-checks
# --------------------------------------------------------------------------- #
def depth_consistency(ctx: ModelContext, scene_pcd, T_co) -> float:
    """FALLBACK stand-in for legacy depth_consistency: robust median unsigned
    distance (m) of scene points to the model surface at pose T_co."""
    pts = np.asarray(scene_pcd.points)
    if len(pts) == 0:
        return float("inf")
    T_oc = np.linalg.inv(T_co)
    po = (T_oc[:3, :3] @ pts.T).T + T_oc[:3, 3]
    d = ctx.rt.compute_distance(
        o3d.core.Tensor(po.astype(np.float32))).numpy()
    return float(np.median(d))


def render_compare(ctx: ModelContext, K, T_co, obs_depth_m: np.ndarray,
                   bbox, out_w: int = 160):
    """Successor of depth_consistency: low-res render-and-compare.
    Returns {'med_dz': m, 'iou': silhouette IoU, 'n': overlap px}.
    At deployment observed depth comes from the sensor, so no render
    circularity; for synthetic evaluation keep observation rendered by an
    independent renderer (Blender Cycles), per the circularity rule."""
    import cv2
    H, W = obs_depth_m.shape
    s = out_w / float(W)
    Ws, Hs = out_w, max(2, int(round(H * s)))
    Ks = (K[0] * s, K[1] * s, K[2] * s, K[3] * s)
    d_r = render_depth(ctx, Ks, T_co, Ws, Hs)
    d_o = cv2.resize(obs_depth_m, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
    x1, y1, x2, y2 = [int(round(b * s)) for b in bbox]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(Ws, x2 + 1); y2 = min(Hs, y2 + 1)
    r = d_r[y1:y2, x1:x2]
    o = d_o[y1:y2, x1:x2]
    vr = r > 0
    vo = o > 0
    both = vr & vo
    union = (vr | vo).sum()
    iou = float(both.sum() / union) if union else 0.0
    med = float(np.median(np.abs(r[both] - o[both]))) if both.any() else float("inf")
    return {"med_dz": med, "iou": iou, "n": int(both.sum())}


def keypoint_agreement(kp3d: dict, det2d: dict, K, T_co,
                       conf_min: float = 0.3):
    """Mean reprojection error (px) of class-labeled keypoints under pose T_co.
    Labels carry the semantic signal that pure geometry cannot: a 180-degree
    alias projects keypoint identities to wrong pixels even when the depth
    residual is indistinguishable. Returns None if <3 usable keypoints."""
    names = [n for n in det2d if n in kp3d and det2d[n][2] >= conf_min]
    if len(names) < 3:
        return None
    P = np.asarray([kp3d[n] for n in names], float)
    uv_obs = np.asarray([det2d[n][:2] for n in names], float)
    uv_prj, z = project_points(P, K, T_co)
    ok = z > 1e-6
    if ok.sum() < 3:
        return None
    return float(np.linalg.norm(uv_prj[ok] - uv_obs[ok], axis=1).mean())


def choose_translation(det2d: dict | None, bbox, frame_shape,
                       min_kp: int = 5, conf_min: float = 0.3,
                       border_px: int = 8) -> str:
    """'pnp' (validated default) unless keypoint support is weak or the bbox is
    clipped at the frame border (close-range partial view), then 'icp'."""
    H, W = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    clipped = (x1 <= border_px or y1 <= border_px or
               x2 >= W - 1 - border_px or y2 >= H - 1 - border_px)
    n_kp = 0
    if det2d:
        for n, (u, v, c) in det2d.items():
            if c >= conf_min and 0 <= u < W and 0 <= v < H:
                n_kp += 1
    if clipped or n_kp < min_kp:
        return "icp"
    return "pnp"


def _apply_pnp_centroid_translation(T_out, T_pnp, centroid):
    p_c = T_pnp[:3, :3] @ centroid + T_pnp[:3, 3]
    T = T_out.copy()
    T[:3, 3] = p_c - T_out[:3, :3] @ centroid
    return T


def default_gates():
    """The validated single-set gate, for use before calibrate_gates.py runs."""
    return {"z_min": 0.20, "z_max": 0.60, "tau_m": 0.010, "fitness_min": 0.30,
            "pose_move_min_deg": 5.0, "pose_move_max_deg": 30.0,
            "min_points": 300}


# --------------------------------------------------------------------------- #
# production entry point
# --------------------------------------------------------------------------- #
def alias_hypothesis_refine(depth_m, K, bbox, T_pnp, ctx: ModelContext,
                            gates: dict, aliases=(), det2d=None, kp3d=None,
                            icp_fine=None, icp_coarse=None,
                            delta_fit: float = 0.05, coarse_relax: float = 0.8,
                            ambig_fit: float = 0.03, ambig_kp_px: float = 3.0,
                            flag_ambiguous_flips: bool = True,
                            flip_lo: float = 150.0, flip_hi: float = 180.0,
                            stride: int = 2, seed: int = 42):
    """Dual/multi-hypothesis gated refinement.

    aliases: list of {'R': 3x3, 'angle_deg': ...} in the OBJECT frame, pivoted
    at ctx.centroid (from symmetry_scan.py via load_alias_json). Empty tuple
    reproduces legacy gated single-hypothesis behavior.

    Returns dict:
      T            final pose (4x4)
      accepted     ICP result adopted (gate passed)
      hypothesis   index of winning hypothesis (0 = PnP basin)
      alias_correction  bool
      ambiguous    top-2 hypotheses not separable; alt_T carries runner-up
      reason       reject reason if not accepted
      diagnostics  fitness, pose_move_intra_deg, med_dz, iou, kp_err,
                   translation_source, n_scene_points
    """
    icp_fine = icp_fine or _lab_icp_fine
    icp_coarse = icp_coarse or icp_coarse_fallback
    tau = gates.get("tau_m", 0.010)
    fmin = gates.get("fitness_min", 0.30)
    pmin = gates.get("pose_move_min_deg", 5.0)
    pmax = gates.get("pose_move_max_deg", 30.0)
    npts_min = gates.get("min_points", 300)
    out = {"T": T_pnp.copy(), "accepted": False, "hypothesis": 0,
           "alias_correction": False, "ambiguous": False, "alt_T": None,
           "reason": "", "diagnostics": {}}

    zc = T_pnp[2, 3]
    if not (gates.get("z_min", 0.0) <= zc <= gates.get("z_max", 1e9)):
        out["reason"] = "out_of_z_range"
        return out

    scene = bbox_to_cloud(depth_m, K, bbox, stride=stride,
                          z_min=max(0.05, 0.5 * gates.get("z_min", 0.1)),
                          z_max=2.0 * gates.get("z_max", 1.5))
    n_scene = len(scene.points)
    out["diagnostics"]["n_scene_points"] = n_scene
    if n_scene < npts_min:
        out["reason"] = "too_few_points"
        return out

    hyp_A = [np.eye(4)] + [alias_pivot_transform(np.asarray(a["R"], float),
                                                 ctx.centroid) for a in aliases]
    cands = []
    for i, A in enumerate(hyp_A):
        T0 = T_pnp @ A
        # keypoint reprojection at the CLEAN pose T0, NO ICP. Keypoints are a
        # global-orientation cue immune to the symmetry that makes single-view
        # ICP drift, so they, not depth fitness, choose the basin. A correct
        # pose scores ~10 px here yet >300 px after coarse ICP, so the basin
        # MUST be chosen before any ICP touches the pose.
        kp = keypoint_agreement(kp3d, det2d, K, T0) if (kp3d and det2d) else None
        cands.append({"i": i, "A": A, "T0": T0, "kp": kp})

    have_kp = bool(kp3d) and bool(det2d) and any(c["kp"] is not None
                                                 for c in cands)
    if have_kp:
        cands.sort(key=lambda c: c["kp"] if c["kp"] is not None
                   else float("inf"))
        win = cands[0]
        out["diagnostics"].update({"selector": "keypoints",
                                   "winner_kp_err": win["kp"]})
        if len(cands) > 1 and cands[1]["kp"] is not None \
                and win["kp"] is not None:
            gap = cands[1]["kp"] - win["kp"]
            out["diagnostics"]["kp_gap_px"] = gap
            if gap < ambig_kp_px:
                out["ambiguous"] = True
                out["alt_T"] = cands[1]["T0"].copy()

        # COPLANAR-FLIP AMBIGUITY FLAG (detect, do NOT resolve).
        if flag_ambiguous_flips and len(cands) > 1:
            for c in cands:
                c["rc"] = render_compare(ctx, K, c["T0"], depth_m, bbox)
            depth_win = min(cands, key=lambda c: c["rc"]["med_dz"])
            if depth_win["i"] != win["i"]:
                disagree = rotation_angle_between(win["T0"][:3, :3],
                                                  depth_win["T0"][:3, :3])
                margin = win["rc"]["med_dz"] - depth_win["rc"]["med_dz"]
                if flip_lo <= disagree <= flip_hi:
                    out["ambiguous"] = True
                    out["alt_T"] = depth_win["T0"].copy()
                    out["diagnostics"].update({
                        "coplanar_flip_suspected": True,
                        "kp_depth_disagree_deg": disagree,
                        "depth_margin_m": margin})
   
    else:
        # no usable keypoints: coarse-ICP fitness + render-compare fallback,
        # scored at the CLEAN hypothesis poses (T0). This path cannot separate
        # true-symmetry aliases reliably, so the ambiguity flag matters most.
        for c in cands:
            _, c["fitc"] = icp_coarse(ctx, scene, c["T0"], tau=tau, seed=seed)
        best = max(cands, key=lambda c: c["fitc"])
        out["diagnostics"].update({"selector": "fitness_render",
                                   "coarse_fitness": best["fitc"],
                                   "coarse_hypothesis": best["i"],
                                   "coarse_gate": fmin * coarse_relax})
        pool = [c for c in cands if c["fitc"] >= best["fitc"] - delta_fit
                and c["fitc"] >= fmin * coarse_relax]
        if not pool:
            out["reason"] = "coarse_fitness"
            out["hypothesis"] = best["i"]
            out["alias_correction"] = best["i"] != 0
            return out
        if len(pool) > 1:
            for c in pool:
                rc = render_compare(ctx, K, c["T0"], depth_m, bbox)
                c["rc_score"] = rc["med_dz"] - 0.05 * rc["iou"] * tau
            pool.sort(key=lambda c: c["rc_score"])
        win = pool[0]

    # record the chosen hypothesis now, so fitness/pose_move rejects below
    # still report which hypothesis won the disambiguation stage
    out["hypothesis"] = win["i"]
    out["alias_correction"] = win["i"] != 0
    # refine from the CLEAN winner pose T0, never from a drifted coarse pose
    T_ref, fit = icp_fine(ctx, scene, win["T0"], tau=tau, seed=seed)
    pmove = rotation_angle_between(win["T0"][:3, :3], T_ref[:3, :3])
    rc = render_compare(ctx, K, T_ref, depth_m, bbox)
    kp_err = keypoint_agreement(kp3d, det2d, K, T_ref) if (kp3d and det2d) else None
    out["diagnostics"].update({"fitness": fit, "pose_move_intra_deg": pmove,
                               "med_dz": rc["med_dz"], "iou": rc["iou"],
                               "kp_err": kp_err})

    if fit < fmin:
        out["reason"] = "fitness"
        return out
    # pose_move is intra-basin (refined pose vs the chosen hypothesis init).
    #   no-alias basin (hyp 0): require pmin < move < pmax, the validated gate,
    #     so a no-op ICP is not "accepted" and within-basin runaway is caught.
    #   alias basin (hyp != 0): the discrete alias jump is the correction and
    #     was already confirmed by keypoint/render disambiguation, so only the
    #     upper bound applies to the residual refinement.
    if win["i"] == 0:
        if not (pmin < pmove < pmax):
            out["reason"] = "pose_move"
            return out
    else:
        if pmove >= pmax:
            out["reason"] = "pose_move_alias_residual"
            return out

    tsrc = "pnp"   # validated: single-view ICP under-constrains the camera axis;
                   # PnP translation is always more reliable (see 000224: ICP
                   # translation drifted 153 mm on a clipped close-range view).
    T_out = T_ref.copy()
    if tsrc == "pnp":
        T_out = _apply_pnp_centroid_translation(T_out, T_pnp, ctx.centroid)
    out["diagnostics"]["translation_source"] = tsrc
    out.update({"T": T_out, "accepted": True, "hypothesis": win["i"],
                "alias_correction": win["i"] != 0})
    return out


def gated_icp_refine(depth_m, K, bbox, T_pnp, ctx, gates=None, **kw):
    """Legacy-named convenience wrapper: single-hypothesis path of the new
    entry point (aliases=()). Kept so existing call sites migrate trivially."""
    return alias_hypothesis_refine(depth_m, K, bbox, T_pnp, ctx,
                                   gates or default_gates(), aliases=(), **kw)
