"""
Single-frame ICP smoke test — matches the LOCKED pipeline.
Run from the solver dir:  python3 icp_smoke_test.py [FRAME]

Purpose:
  1. Go/no-go check that the locked pipeline refines a single frame.
  2. With DEBUG_DUMP=True, write colored .ply files for a before/after figure:
       fig_target_cloud.ply   - observed depth cloud (gray)
       fig_mesh_pnp.ply       - mesh at the PnP pose (red = before)
       fig_mesh_refined.ply   - mesh at the refined pose (green = after)
     Load all three together in MeshLab/Open3D for the overlay figure.

Uses the deployed configuration exactly: alias_hypothesis_refine with the lab
ICP default (3 mm target downsample, max_iter=20), gates_final.json, and
PnP translation. So the figure matches the reported numbers.

Frame choice for figures:
  - "method working" overlay: pick a MODERATE-error frame (PnP 15-25 deg) so the
    red mesh is visibly misaligned and the green mesh visibly snaps on.
  - "flip limitation" figure: pick an ALIAS frame (PnP ~180 deg); the mesh at the
    flipped pose still fits the visible surface — that is the whole point.
"""
import sys
import cv2
import numpy as np
import json
import os
import open3d as o3d

from modules.utils import yolo, pnp, depth, error_analyzer
from modules.utils import depth_v2 as dv2
from modules.utils.threeD_mesh import (
    load_obj_vertices, load_obj_faces, load_blender_matrix)
from modules.utils.constants_synth import ConstantsSynth

DEBUG_DUMP = True

# ----------------------------------------------------------------------
# PATHS — edit BASE/FRAME to your dataset. Everything else is the locked repo.
# ----------------------------------------------------------------------
HOME  = "/home/ethan_vision/Vision_with_depth/Robot-Vision"
BASE  = f"{HOME}/data generator/utils/test_export_close_300"
FRAME = sys.argv[1] if len(sys.argv) > 1 else "000224"

MODEL_PATH  = f"{HOME}/estimator/weights/format_3.4/best.pt"
#MODEL_PATH="/home/ethan_vision/Vision_with_depth/Robot-Vision/TRAIN/training/runs/pose/runs_spacecraft/full100/weights/best.pt"
COORDS_FILE = f"{HOME}/estimator/model/coords/format_3/coords.json"
MESH_FILE   = f"{HOME}/estimator/model/spacecraft.obj"          # locked mesh
KIT         = f"{HOME}/estimator/solver/modules/utils"
# ----------------------------------------------------------------------

img_path   = f"{BASE}/images/{FRAME}.png"
depth_path = f"{BASE}/depth/{FRAME}.exr"
gt_path    = f"{BASE}/transformation_matrices/{FRAME}.txt"

frame = cv2.imread(img_path)
if frame is None:
    raise FileNotFoundError(f"RGB not found: {img_path}")
depth_map = depth.load_depth_exr(depth_path)

CM = np.asarray(ConstantsSynth.cam_mat)
K  = (float(CM[0, 0]), float(CM[1, 1]), float(CM[0, 2]), float(CM[1, 2]))

# --- YOLO + PnP (both detection fixes live in run_inference) ---
y = yolo.YOLODetect(MODEL_PATH)
p = pnp.PoseSolver()
p.initialize(COORDS_FILE, y.get_class_names())
verts = load_obj_vertices(MESH_FILE)
faces = load_obj_faces(MESH_FILE)

# --- locked kit setup ---
ctx = dv2.ModelContext(MESH_FILE)
aliases, _ = dv2.load_alias_json(f"{KIT}/alias.json")
gates = json.load(open(f"{KIT}/gates_final.json"))
kp3d  = json.load(open(f"{KIT}/keypoints3d.json"))
kptord = json.load(open(f"{KIT}/kpt_order.json"))

classes, kpts, kconf, bboxes, _ = y.run_inference(frame)
if len(bboxes) == 0:
    raise RuntimeError("YOLO detected nothing — pick a frame with a clear detection.")

ok, rvec, tvec, *_ = p.format_multi_class_keypoints_and_solve_pose(
    kpts, classes, kpts_conf=kconf)
if not ok:
    raise RuntimeError("PnP failed on this frame.")
R_pnp, _ = cv2.Rodrigues(rvec)
T_pnp = np.eye(4); T_pnp[:3, :3] = R_pnp; T_pnp[:3, 3] = np.asarray(tvec).ravel()

# --- named 2D keypoints for the kit ---
det2d = {}
for di, cid in enumerate(classes):
    f = y.get_class_names()[int(cid)]
    if f not in kptord:
        continue
    for idx, nm in enumerate(kptord[f]):
        if idx < len(kpts[di]):
            det2d[nm] = (float(kpts[di][idx][0]), float(kpts[di][idx][1]),
                         float(kconf[di][idx]))

# --- LOCKED pipeline refinement (lab ICP default, 3mm downsample, max_iter=20,
#     PnP translation, gates_final.json) ---
res = dv2.alias_hypothesis_refine(depth_map, K, tuple(bboxes[0]), T_pnp,
                                  ctx, gates, aliases=aliases,
                                  det2d=det2d, kp3d=kp3d)
T_out = res["T"]
R_out = T_out[:3, :3]
t_out = T_out[:3, 3].reshape(3, 1)
print(f"[locked]  used={res['accepted']}  hyp={res['hypothesis']}  "
      f"fitness={res['diagnostics'].get('fitness', 0.0):.3f}  "
      f"pose_move={res['diagnostics'].get('pose_move_intra_deg', 0.0):.2f} deg  "
      f"reason={res['reason']}  ambiguous={res['ambiguous']}")

# --- error vs ground truth ---
R_gt, t_gt = load_blender_matrix(gt_path)
a = error_analyzer.Analyzer()
rot_pnp = a.getRotationError(R_pnp, R_gt); rot_out = a.getRotationError(R_out, R_gt)
tr_pnp  = a.getTranslationError(tvec, t_gt); tr_out = a.getTranslationError(t_out, t_gt)
print(f"rot   PnP {rot_pnp:.2f}  ->  out {rot_out:.2f} deg")
print(f"tran  PnP {tr_pnp:.4f}  ->  out {tr_out:.4f} m")

# --- figure dump: target cloud + mesh at PnP (red) + mesh at refined (green) ---
if DEBUG_DUMP:
    from modules.utils.depth import _visible_source, _pose_to_matrix

    # observed depth cloud, isolated the same way the pipeline isolates it
    cloud = np.asarray(
        dv2.bbox_to_cloud(depth_map, K, tuple(bboxes[0]),
                          z_min=0.05, z_max=1.0).points)
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud))
    tgt.paint_uniform_color([0.6, 0.6, 0.6])          # gray
    o3d.io.write_point_cloud("fig_target_cloud.ply", tgt)

    # visible mesh surface at the PnP pose (before) — red
    mesh_pnp = _visible_source(verts, faces, R_pnp, tvec, 5000)
    mesh_pnp.transform(_pose_to_matrix(R_pnp, tvec))
    mesh_pnp.paint_uniform_color([0.85, 0.15, 0.15])  # red
    o3d.io.write_point_cloud("fig_mesh_pnp.ply", mesh_pnp)

    # visible mesh surface at the refined pose (after) — green
    mesh_ref = _visible_source(verts, faces, R_out, t_out, 5000)
    mesh_ref.transform(_pose_to_matrix(R_out, t_out))
    mesh_ref.paint_uniform_color([0.15, 0.75, 0.20])  # green
    o3d.io.write_point_cloud("fig_mesh_refined.ply", mesh_ref)

    print("\nwrote figure files (load all three together):")
    print("  fig_target_cloud.ply   (gray  = observed depth)")
    print("  fig_mesh_pnp.ply       (red   = mesh at PnP pose, before)")
    print("  fig_mesh_refined.ply   (green = mesh at refined pose, after)")
    print(f"  target centroid  {np.round(cloud.mean(0), 4)}")

# --- verdict ---
print("-" * 40)
if not res["accepted"]:
    print(f"GATE REJECTED -> kept PnP ({rot_pnp:.2f} deg). "
          f"Correct if PnP was already good (reason={res['reason']}).")
elif rot_out < rot_pnp:
    print(f"GATE ACCEPTED -> improved {rot_pnp:.2f} -> {rot_out:.2f} deg. Good.")
else:
    print(f"GATE ACCEPTED but WORSENED {rot_pnp:.2f} -> {rot_out:.2f} deg. "
          f"Check frame (possible alias).")
