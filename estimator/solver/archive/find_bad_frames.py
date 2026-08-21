"""
Find frames where PnP fails (large rotation error) - candidates to test
whether depth/ICP can RECOVER a bad pose. No ICP here; just PnP vs GT.

Run from the solver dir:  python3 find_bad_frames.py
"""
import os
import glob
import cv2
import numpy as np

from modules.utils import yolo, pnp, error_analyzer
from modules.utils.threeD_mesh import load_blender_matrix

BASE        = "/home/sabal/Vision_with_depth/Robot-Vision/data generator/utils/test_export_new_config"
MODEL_PATH  = "/home/sabal/Vision_with_depth/Robot-Vision/estimator/weights/format_3.4/best.pt"
COORDS_FILE = "/home/sabal/Vision_with_depth/Robot-Vision/estimator/model/coords/format_3/coords.json"

img_dir = f"{BASE}/images"
gt_dir  = f"{BASE}/transformation_matrices"

y = yolo.YOLODetect(MODEL_PATH)
p = pnp.PoseSolver(); p.initialize(COORDS_FILE, y.get_class_names())
a = error_analyzer.Analyzer()

rows = []   # (frame, detected, rot_err, trans_err)
images = sorted(glob.glob(f"{img_dir}/*.png"))
for img_path in images:
    name = os.path.splitext(os.path.basename(img_path))[0]
    gt_path = f"{gt_dir}/{name}.txt"
    if not os.path.exists(gt_path):
        continue
    frame = cv2.imread(img_path)
    classes, kpts, kconf, bboxes, _ = y.run_inference(frame)
    if len(bboxes) == 0:
        rows.append((name, False, None, None))
        continue
    ok, rvec, tvec, *_ = p.format_multi_class_keypoints_and_solve_pose(kpts, classes, kpts_conf=kconf)
    if not ok:
        rows.append((name, False, None, None))
        continue
    R_pnp, _ = cv2.Rodrigues(rvec)
    R_gt, t_gt = load_blender_matrix(gt_path)
    rot = a.getRotationError(R_pnp, R_gt)
    tr  = a.getTranslationError(tvec, t_gt)
    rows.append((name, True, float(rot), float(tr)))

detected = [r for r in rows if r[1]]
missed   = [r for r in rows if not r[1]]
print(f"\nframes: {len(rows)} | detected: {len(detected)} | no-detection: {len(missed)}")

if detected:
    rots = np.array([r[2] for r in detected])
    print(f"rotation error  median {np.median(rots):.2f}  mean {rots.mean():.2f}  max {rots.max():.2f} deg")
    print(f"frames >10 deg: {(rots>10).sum()} | >90 deg: {(rots>90).sum()} | >150 deg: {(rots>150).sum()}")

    print("\n--- WORST 10 PnP frames (best ICP-recovery candidates) ---")
    for name, _, rot, tr in sorted(detected, key=lambda r: -r[2])[:10]:
        print(f"  {name}   rot {rot:7.2f} deg   trans {tr:.4f} m")

if missed:
    print("\nno-detection frames:", [m[0] for m in missed])
