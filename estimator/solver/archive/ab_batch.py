"""
A/B batch: PnP-only vs PnP+ICP across all generated frames.

Writes per-frame CSV and prints the summary that matters for the thesis:
  - rotation error reduction (PnP vs ICP), overall and on the bad-frame tail
  - translation error change
  - regression count (frames where ICP made it worse)
  - detection failures logged explicitly (not skipped)

Run from the solver dir:  python3 ab_batch.py
"""
import os
import glob
import csv
import cv2
import numpy as np

from modules.utils import yolo, pnp, depth, error_analyzer
from modules.utils.threeD_mesh import load_obj_vertices, load_obj_faces, load_blender_matrix
from modules.utils.constants_synth import ConstantsSynth

# ----------------------------------------------------------------------
BASE        = "/home/sabal/Vision_with_depth/Robot-Vision/data generator/utils/test_export_new_config"
MODEL_PATH  = "/home/sabal/Vision_with_depth/Robot-Vision/estimator/weights/format_3.4/best.pt"
COORDS_FILE = "/home/sabal/Vision_with_depth/Robot-Vision/estimator/model/coords/format_3/coords.json"
MESH_FILE   = "/home/sabal/Vision_with_depth/Robot-Vision/estimator/model/spacecraft.obj"
OUT_CSV     = "ab_results.csv"
Z_MAX       = 0.6      # close-range depth cutoff for the cloud
# ----------------------------------------------------------------------

img_dir   = f"{BASE}/images"
depth_dir = f"{BASE}/depth"
gt_dir    = f"{BASE}/transformation_matrices"

y = yolo.YOLODetect(MODEL_PATH)
p = pnp.PoseSolver(); p.initialize(COORDS_FILE, y.get_class_names())
a = error_analyzer.Analyzer()
verts = load_obj_vertices(MESH_FILE)
faces = load_obj_faces(MESH_FILE)

# measure mesh<->keypoint origin offset once
import json
_kp = json.load(open(COORDS_FILE)); _locs = []
def _walk(o):
    if isinstance(o, dict):
        if 'location' in o: _locs.append(o['location'])
        else:
            for x in o.values(): _walk(x)
    elif isinstance(o, list):
        for x in o: _walk(x)
_walk(_kp); _locs = np.array(_locs)

rows = []
images = sorted(glob.glob(f"{img_dir}/*.png"))
for img_path in images:
    name = os.path.splitext(os.path.basename(img_path))[0]
    gt_path    = f"{gt_dir}/{name}.txt"
    depth_path = f"{depth_dir}/{name}.exr"
    if not (os.path.exists(gt_path) and os.path.exists(depth_path)):
        continue

    frame = cv2.imread(img_path)
    classes, kpts, kconf, bboxes, _ = y.run_inference(frame)
    if len(bboxes) == 0:
        rows.append({"frame": name, "detected": 0})
        continue

    ok, rvec, tvec, *_ = p.format_multi_class_keypoints_and_solve_pose(kpts, classes, kpts_conf=kconf)
    if not ok:
        rows.append({"frame": name, "detected": 0})
        continue
    R_pnp, _ = cv2.Rodrigues(rvec)
    R_gt, t_gt = load_blender_matrix(gt_path)
    rot_pnp = a.getRotationError(R_pnp, R_gt)
    tr_pnp  = a.getTranslationError(tvec, t_gt)

    depth_map = depth.load_depth_exr(depth_path)
    cloud = depth.bbox_to_cloud(depth_map, bboxes[0], cam_mat=ConstantsSynth.cam_mat,
                                depth_scale=1.0, z_max=Z_MAX, isolate_object=True)
    R_icp, t_icp, fit, rmse = depth.icp_refine(R_pnp, tvec, verts, faces, cloud)
    rot_icp = a.getRotationError(R_icp, R_gt)
    tr_icp  = a.getTranslationError(t_icp, t_gt)

    rows.append({"frame": name, "detected": 1,
                 "rot_pnp": rot_pnp, "rot_icp": rot_icp,
                 "tr_pnp": tr_pnp, "tr_icp": tr_icp,
                 "fitness": fit, "rmse_mm": rmse * 1000,
                 "cloud_pts": cloud.shape[0]})

# ---- write CSV ----
fields = ["frame", "detected", "rot_pnp", "rot_icp", "tr_pnp", "tr_icp",
          "fitness", "rmse_mm", "cloud_pts"]
with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for r in rows: w.writerow(r)
print("wrote", OUT_CSV)

# ---- summary ----
det = [r for r in rows if r["detected"] == 1]
missed = [r for r in rows if r["detected"] == 0]
rp = np.array([r["rot_pnp"] for r in det]); ri = np.array([r["rot_icp"] for r in det])
tp = np.array([r["tr_pnp"]  for r in det]); ti = np.array([r["tr_icp"]  for r in det])

print(f"\nframes {len(rows)} | detected {len(det)} | no-detection {len(missed)}")
print("\n=== ROTATION error (deg) ===")
print(f"  PnP : median {np.median(rp):.2f}  mean {rp.mean():.2f}  max {rp.max():.2f}")
print(f"  ICP : median {np.median(ri):.2f}  mean {ri.mean():.2f}  max {ri.max():.2f}")
print(f"  frames >10deg: PnP {(rp>10).sum()} -> ICP {(ri>10).sum()}")

print("\n=== TRANSLATION error (m) ===")
print(f"  PnP : median {np.median(tp):.4f}  mean {tp.mean():.4f}")
print(f"  ICP : median {np.median(ti):.4f}  mean {ti.mean():.4f}")

rot_improved = (ri < rp).sum(); rot_worse = (ri > rp).sum()
print(f"\nrotation: improved {rot_improved} | worsened {rot_worse} (regressions)")

# focus on the bad-frame tail (where ICP should help most)
tail = [r for r in det if r["rot_pnp"] > 10]
if tail:
    print("\n=== BAD-FRAME TAIL (PnP rot > 10 deg) ===")
    for r in sorted(tail, key=lambda r: -r["rot_pnp"]):
        print(f"  {r['frame']}  rot {r['rot_pnp']:6.2f} -> {r['rot_icp']:6.2f}"
              f"   tr {r['tr_pnp']:.4f} -> {r['tr_icp']:.4f}  (fit {r['fitness']:.2f})")

if missed:
    print("\nno-detection:", [m["frame"] for m in missed])
