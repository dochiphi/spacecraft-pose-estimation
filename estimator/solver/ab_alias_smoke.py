"""ab_alias_smoke.py - three-arm gated evaluation on in-range frames.

Arms (decision made WITHOUT ground truth; GT used only to score after):
  pnp    : YOLO + PnP pose as-is
  gated  : legacy single-hypothesis depth.gated_icp_refine (your old gate)
  alias  : depthkit_v2 alias_hypothesis_refine (multi-hypothesis, calibrated
           gates.json + alias.json + 24 keypoints)

This is a SMOKE TEST, not a thesis result: it filters to the close-range
frames (object Z within the gate) and there may be few or no true alias frames
in that subset, so read it only as "the three-arm machinery runs and the arms
produce sane numbers", never as "the method helps".

Run from the solver dir:  python3 ab_alias_smoke.py
"""
import os, glob, csv, json
import cv2
import numpy as np
import sys
from modules.utils.d435i_noise import D435iSim, params_from_json, D435iParams

from modules.utils import yolo, pnp, depth, error_analyzer
from modules.utils.threeD_mesh import (load_obj_vertices, load_obj_faces,
                                       load_blender_matrix)
from modules.utils.constants_synth import ConstantsSynth
from modules.utils import depth_v2 as dv2

# ---- paths: fixed to this machine (were /home/sabal in the originals) ----
HOME  = "/home/ethan_vision"
BASE  = f"{HOME}/Vision_with_depth/Robot-Vision/data generator/utils/test_export_05_60_3000"
MODEL = f"{HOME}/Vision_with_depth/Robot-Vision/estimator/weights/format_3.4/best.pt"
COORDS= f"{HOME}/Vision_with_depth/Robot-Vision/estimator/model/coords/format_3/coords.json"
MESH  = f"{HOME}/Vision_with_depth/Robot-Vision/estimator/model/spacecraft.obj"
KIT   = f"{HOME}/Vision_with_depth/Robot-Vision/estimator/solver/modules/utils"
USE_NOISE = "--noise" in sys.argv
_noise_path = os.path.join(KIT, "noise.json")
_npar = (params_from_json(json.load(open(_noise_path)))
         if os.path.exists(_noise_path) else D435iParams())
if USE_NOISE:
    print(f"[noise] ON, sigma_d={_npar.sigma_d_px:.3f}px from noise.json")
# GATES = os.path.join(KIT, "gates_synth.json")   # synthetic-scale gates
GATES = os.path.join(KIT, "gates_final.json")
OUT_CSV = "ab_alias_smoke.csv"

# synthetic camera intrinsics (fx, fy, cx, cy) at 1280x720
CM = np.asarray(ConstantsSynth.cam_mat)
K  = (float(CM[0, 0]), float(CM[1, 1]), float(CM[0, 2]), float(CM[1, 2]))

img_dir, depth_dir, gt_dir = f"{BASE}/images", f"{BASE}/depth", f"{BASE}/transformation_matrices"

y = yolo.YOLODetect(MODEL)
p = pnp.PoseSolver(); p.initialize(COORDS, y.get_class_names())
a = error_analyzer.Analyzer()
verts, faces = load_obj_vertices(MESH), load_obj_faces(MESH)

# kit artifacts (built once)
ctx = dv2.ModelContext(MESH)

# --- adapter: expose the lab depth.icp_refine to the kit's icp_fine slot ---
def lab_icp_fine(kit_ctx, scene_pcd, T_init, tau=0.010, seed=42, **_):
    """Bridge depth.icp_refine into the kit's (ctx, scene, T_init, tau, seed)
    -> (T_4x4, fitness) contract. mesh_offset=None: mesh and keypoints share a
    frame here (verified: keypoints lie 0.0 mm on the mesh surface)."""
    R_init = np.asarray(T_init)[:3, :3]
    t_init = np.asarray(T_init)[:3, 3].reshape(3, 1)
    cloud = np.asarray(scene_pcd.points, dtype=np.float64)
    R, t, fit, rmse = depth.icp_refine(
        R_init, t_init, verts, faces, cloud,
        max_corr_dist=tau, mesh_offset=None)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).ravel()
    return T, float(fit)
    
aliases, _ = dv2.load_alias_json(os.path.join(KIT, "alias.json"))
gates = json.load(open(GATES))
kp3d = json.load(open(os.path.join(KIT, "keypoints3d.json")))
kptord = json.load(open(os.path.join(KIT, "kpt_order.json")))
print(f"[kit] aliases={len(aliases)} gates z=[{gates['z_min']},{gates['z_max']}] "
      f"fit_min={gates['fitness_min']} kp3d={len(kp3d)}")

Z_LO, Z_HI = gates["z_min"], gates["z_max"]


def build_det2d(classes, kpts, kconf):
    det = {}
    for di, cid in enumerate(classes):
        face = y.get_class_names()[int(cid)]
        if face not in kptord:
            continue
        kk, cf = kpts[di], kconf[di]
        for idx, name in enumerate(kptord[face]):
            if idx >= len(kk):
                break
            det[name] = (float(kk[idx][0]), float(kk[idx][1]), float(cf[idx]))
    return det


rows, skipped_range = [], 0
for img_path in sorted(glob.glob(f"{img_dir}/*.png")):
    name = os.path.splitext(os.path.basename(img_path))[0]
    gt_path, depth_path = f"{gt_dir}/{name}.txt", f"{depth_dir}/{name}.exr"
    if not (os.path.exists(gt_path) and os.path.exists(depth_path)):
        continue
    R_gt, t_gt = load_blender_matrix(gt_path)
    z_obj = float(np.asarray(t_gt).ravel()[2])
    if not (Z_LO <= z_obj <= Z_HI):          # in-range filter
        skipped_range += 1
        continue

    frame = cv2.imread(img_path)
    classes, kpts, kconf, bboxes, _ = y.run_inference(frame)
    if len(bboxes) == 0:
        rows.append({"frame": name, "detected": 0}); continue
    ok, rvec, tvec, *_ = p.format_multi_class_keypoints_and_solve_pose(
        kpts, classes, kpts_conf=kconf)
    if not ok:
        rows.append({"frame": name, "detected": 0}); continue
    R_pnp, _ = cv2.Rodrigues(rvec)

    depth_map = depth.load_depth_exr(depth_path)
    if USE_NOISE:
        # synthetic intrinsics for this set; deterministic per-frame seed
        _p = D435iParams(**{**_npar.__dict__})
        _p.fx, _p.fy = K[0], K[1]
        depth_map = D435iSim(_p, seed=hash(name) & 0xffff, cx=K[2], cy=K[3])(depth_map)

    # arm 2: legacy gated (old cloud + old gate)
    cloud = depth.bbox_to_cloud(depth_map, bboxes[0], cam_mat=CM,
                                depth_scale=1.0, z_max=0.6, isolate_object=True)
    Rg, tg, used_g, fit_g, move_g = depth.gated_icp_refine(
        R_pnp, tvec, verts, faces, cloud)

    # arm 3: kit alias refine
    T_pnp = np.eye(4); T_pnp[:3, :3] = R_pnp; T_pnp[:3, 3] = np.asarray(tvec).ravel()
    det2d = build_det2d(classes, kpts, kconf)
    if not det2d:
        print(f"{name}: EMPTY det2d")
    else:
        # is keypoint_agreement actually discriminating hyp0 from an alias?
        from modules.utils.depth_v2 import keypoint_agreement, alias_pivot_transform
        e0 = keypoint_agreement(kp3d, det2d, K, T_pnp)
        A1 = alias_pivot_transform(np.asarray(aliases[0]["R"]), ctx.centroid)
        eA = keypoint_agreement(kp3d, det2d, K, T_pnp @ A1)
        print(f"{name}: n_kp={len(det2d)} kp_err hyp0={e0} alias0={eA}")
    res = dv2.alias_hypothesis_refine(depth_map, K, tuple(bboxes[0]), T_pnp,
                                      ctx, gates, aliases=aliases,
                                      det2d=det2d, kp3d=kp3d,
                                      icp_fine=lab_icp_fine)
    Ra, ta = res["T"][:3, :3], res["T"][:3, 3]

    rows.append({
        "frame": name, "detected": 1, "z": round(z_obj, 3),
        "rot_pnp":   a.getRotationError(R_pnp, R_gt),
        "rot_gated": a.getRotationError(Rg, R_gt),
        "rot_alias": a.getRotationError(Ra, R_gt),
        "tr_pnp":  a.getTranslationError(tvec, t_gt),
        "tr_alias": a.getTranslationError(ta.reshape(3, 1), t_gt),
        "g_used": int(used_g),
        "a_used": int(res["accepted"]), "a_hyp": res["hypothesis"],
        "a_fix": int(res["accepted"] and res["alias_correction"]),
        "a_fit": round(res["diagnostics"].get(
            "fitness", res["diagnostics"].get("coarse_fitness", 0.0)), 3),
        "a_move": round(res["diagnostics"].get("pose_move_intra_deg", 0.0), 1),
        "a_reason": res["reason"], "a_ambig": int(res["ambiguous"])})

det = [r for r in rows if r.get("detected") == 1]
with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(det[0].keys())) if det else None
    if w:
        w.writeheader(); [w.writerow(r) for r in det]

print(f"\nin-range frames scored: {len(det)}  (skipped out-of-range: {skipped_range})")
if not det:
    raise SystemExit("no in-range detected frames; nothing to compare")

rp = np.array([r["rot_pnp"] for r in det])
rg = np.array([r["rot_gated"] for r in det])
ra = np.array([r["rot_alias"] for r in det])
print("\n=== ROTATION (deg) ===")
for nm, v in (("PnP", rp), ("Gated", rg), ("Alias", ra)):
    print(f"  {nm:6s} mean {v.mean():6.2f}  median {np.median(v):6.2f}  "
          f">10deg {(v>10).sum():2d}  max {v.max():6.2f}")
print(f"\nalias arm: accepted {sum(r['a_used'] for r in det)}  "
      f"corrections {sum(r['a_fix'] for r in det)}  "
      f"ambiguous {sum(r['a_ambig'] for r in det)}")
print(f"alias vs pnp: improved {(ra<rp-1e-9).sum()}  worsened {(ra>rp+1e-9).sum()}")

fixes = [r for r in det if r["a_fix"]]
if fixes:
    print("\n=== frames where an alias correction was ACCEPTED ===")
    for r in sorted(fixes, key=lambda r: -r["rot_pnp"]):
        print(f"  {r['frame']}  z{r['z']}  rot {r['rot_pnp']:6.2f} -> "
              f"{r['rot_alias']:6.2f}  hyp{r['a_hyp']} move{r['a_move']} "
              f"fit{r['a_fit']}")
else:
    print("\nno alias corrections fired in this subset "
          "(expected if it contains no true 90/180 flips)")
print("wrote", OUT_CSV)
