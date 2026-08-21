"""
Full-batch run of the DEPLOYED pipeline (pose.py --depth logic).
Confirms the gated-ICP result end-to-end, not post-hoc from ab_batch.py.
Writes deployed_batch.csv, prints the summary.

Run:  python3 deployed_batch.py
"""
import os, glob, csv
import cv2
import numpy as np

from modules.utils import yolo, pnp, depth, error_analyzer
from modules.utils.threeD_mesh import load_obj_vertices, load_obj_faces, load_blender_matrix
from modules.utils.constants_synth import ConstantsSynth

BASE        = "/home/ethan_vision/Vision_with_depth/Robot-Vision/data generator/utils/test_export_new_config"
MODEL_PATH  = "/home/ethan_vision/Vision_with_depth/Robot-Vision/estimator/weights/format_3.4/best.pt"
COORDS_FILE = "/home/ethan_vision/Vision_with_depth/Robot-Vision/estimator/model/coords/format_3/coords.json"
MESH_FILE   = "/home/ethan_vision/Vision_with_depth/Robot-Vision/estimator/model/spacecraft.obj"
OUT_CSV     = "deployed_batch.csv"

y = yolo.YOLODetect(MODEL_PATH)
p = pnp.PoseSolver(); p.initialize(COORDS_FILE, y.get_class_names())
a = error_analyzer.Analyzer()
verts = load_obj_vertices(MESH_FILE)
faces = load_obj_faces(MESH_FILE)

rows = []
for img_path in sorted(glob.glob(f"{BASE}/images/*.png")):
    name = os.path.splitext(os.path.basename(img_path))[0]
    gt_path    = f"{BASE}/transformation_matrices/{name}.txt"
    depth_path = f"{BASE}/depth/{name}.exr"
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

    # exact same path pose.py --depth takes
    depth_map = depth.load_depth_exr(depth_path)
    cloud = depth.bbox_to_cloud(depth_map, bboxes[0], cam_mat=ConstantsSynth.cam_mat,
                                depth_scale=1.0, z_max=0.6, isolate_object=True)
    R_out, t_out, used, fit, rot_change = depth.gated_icp_refine(
        R_pnp, tvec, verts, faces, cloud)

    R_gt, t_gt = load_blender_matrix(gt_path)
    rows.append({"frame": name, "detected": 1, "used_icp": int(used),
                 "fitness": fit, "rot_change": rot_change,
                 "rot_pnp": a.getRotationError(R_pnp, R_gt),
                 "rot_out": a.getRotationError(R_out, R_gt),
                 "tr_pnp":  a.getTranslationError(tvec, t_gt),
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

print(f"\nframes {len(rows)} | detected {len(det)} | ICP accepted {used}")
print("\n=== ROTATION (deg) ===")
print(f"  PnP    mean {rp.mean():.2f}  median {np.median(rp):.2f}  p95 {np.percentile(rp,95):.2f}  >10 {(rp>10).sum()}")
print(f"  Gated  mean {ro.mean():.2f}  median {np.median(ro):.2f}  p95 {np.percentile(ro,95):.2f}  >10 {(ro>10).sum()}")
print("\n=== TRANSLATION (m) ===")
print(f"  PnP    mean {tp.mean():.4f}  median {np.median(tp):.4f}")
print(f"  Gated  mean {to.mean():.4f}  median {np.median(to):.4f}")
print(f"\nrotation improved {(ro<rp-1e-9).sum()}  worsened {(ro>rp+1e-9).sum()}")
