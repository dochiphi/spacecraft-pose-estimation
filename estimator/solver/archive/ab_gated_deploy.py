"""
Deployable gated evaluation.

The accept/reject decision is made WITHOUT ground truth (via
depth.gated_icp_refine, using ICP correction angle + fitness only).
Ground truth is used ONLY afterward to score the chosen pose - exactly
how a real deployment would be evaluated offline.

Run from the solver dir:  python3 ab_gated_deploy.py
"""
import os, glob, csv, json
import cv2
import numpy as np

from modules.utils import yolo, pnp, depth, error_analyzer
from modules.utils.threeD_mesh import load_obj_vertices, load_obj_faces, load_blender_matrix
from modules.utils.constants_synth import ConstantsSynth

# ----------------------------------------------------------------------
BASE        = "/home/ethan_vison/Vision_with_depth/Robot-Vision/data generator/utils/test_export_new_config"
MODEL_PATH  = "/home/ethan_vison/Vision_with_depth/Robot-Vision/estimator/weights/format_3.4/best.pt"
COORDS_FILE = "/home/ethan_vison/Vision_with_depth/Robot-Vision/estimator/model/coords/format_3/coords.json"
MESH_FILE   = "/home/ethan_vison/Vision_with_depth/Robot-Vision/estimator/model/spacecraft.obj"
OUT_CSV     = "ab_gated_results.csv"

Z_MAX            = 0.6
FITNESS_MIN      = 0.30      # GT-free gate signal #1
MAX_ROT_CHANGE   = 30.0      # GT-free gate signal #2 (deg)
# ----------------------------------------------------------------------

img_dir   = f"{BASE}/images"
depth_dir = f"{BASE}/depth"
gt_dir    = f"{BASE}/transformation_matrices"

y = yolo.YOLODetect(MODEL_PATH)
p = pnp.PoseSolver(); p.initialize(COORDS_FILE, y.get_class_names())
a = error_analyzer.Analyzer()
verts = load_obj_vertices(MESH_FILE)
faces = load_obj_faces(MESH_FILE)

rows = []
for img_path in sorted(glob.glob(f"{img_dir}/*.png")):
    name = os.path.splitext(os.path.basename(img_path))[0]
    gt_path, depth_path = f"{gt_dir}/{name}.txt", f"{depth_dir}/{name}.exr"
    if not (os.path.exists(gt_path) and os.path.exists(depth_path)):
        continue

    frame = cv2.imread(img_path)
    classes, kpts, kconf, bboxes, _ = y.run_inference(frame)
    if len(bboxes) == 0:
        rows.append({"frame": name, "detected": 0}); continue
    ok, rvec, tvec, *_ = p.format_multi_class_keypoints_and_solve_pose(kpts, classes, kpts_conf=kconf)
    if not ok:
        rows.append({"frame": name, "detected": 0}); continue
    R_pnp, _ = cv2.Rodrigues(rvec)

    depth_map = depth.load_depth_exr(depth_path)
    cloud = depth.bbox_to_cloud(depth_map, bboxes[0], cam_mat=ConstantsSynth.cam_mat,
                                depth_scale=1.0, z_max=Z_MAX, isolate_object=True)

    # --- GATE DECISION: no GT used here ---
    R_out, t_out, used_icp, fit, rot_change = depth.gated_icp_refine(
        R_pnp, tvec, verts, faces, cloud,
        fitness_min=FITNESS_MIN, max_rot_change_deg=MAX_ROT_CHANGE)

    # --- scoring only (GT used here, after the decision) ---
    R_gt, t_gt = load_blender_matrix(gt_path)
    rows.append({"frame": name, "detected": 1,
                 "used_icp": int(used_icp), "fitness": fit, "rot_change": rot_change,
                 "rot_pnp": a.getRotationError(R_pnp, R_gt),
                 "rot_out": a.getRotationError(R_out, R_gt),
                 "tr_pnp":  a.getTranslationError(tvec,  t_gt),
                 "tr_out":  a.getTranslationError(t_out, t_gt)})

with open(OUT_CSV, "w", newline="") as f:
    flds = ["frame","detected","used_icp","fitness","rot_change",
            "rot_pnp","rot_out","tr_pnp","tr_out"]
    w = csv.DictWriter(f, fieldnames=flds); w.writeheader()
    for r in rows: w.writerow(r)
print("wrote", OUT_CSV)

det = [r for r in rows if r["detected"] == 1]
rp = np.array([r["rot_pnp"] for r in det]); ro = np.array([r["rot_out"] for r in det])
tp = np.array([r["tr_pnp"]  for r in det]); to = np.array([r["tr_out"]  for r in det])
used = sum(r["used_icp"] for r in det)

print(f"\nframes {len(rows)} | detected {len(det)} | ICP accepted on {used}")
print("\n=== ROTATION (deg) ===")
print(f"  PnP        mean {rp.mean():.2f}  median {np.median(rp):.2f}  >10deg {(rp>10).sum()}")
print(f"  Gated ICP  mean {ro.mean():.2f}  median {np.median(ro):.2f}  >10deg {(ro>10).sum()}")
print("\n=== TRANSLATION (m) ===")
print(f"  PnP        mean {tp.mean():.4f}  median {np.median(tp):.4f}")
print(f"  Gated ICP  mean {to.mean():.4f}  median {np.median(to):.4f}")
print(f"\nrotation improved {(ro<rp-1e-9).sum()}  worsened {(ro>rp+1e-9).sum()}")

acc = [r for r in det if r["used_icp"]]
if acc:
    print("\n=== frames where ICP was ACCEPTED ===")
    for r in sorted(acc, key=lambda r: -r["rot_pnp"]):
        print(f"  {r['frame']}  rot {r['rot_pnp']:6.2f} -> {r['rot_out']:6.2f}"
              f"   move {r['rot_change']:5.1f}deg  fit {r['fitness']:.2f}")
