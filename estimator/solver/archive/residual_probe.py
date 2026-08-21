"""
Does depth-consistency residual separate ICP WINS from REGRESSIONS?

Fitness (overlap fraction) let some symmetric-alias poses through the gate.
depth_consistency measures how well the observed cloud sits on the mesh at
the ICP pose - a wrong pose should leave a larger residual even if fitness
looked OK. If residual separates wins from regressions, it is a better gate
signal than fitness.

Run:  python3 residual_probe.py
"""
import cv2
import numpy as np

from modules.utils import yolo, pnp, depth, error_analyzer
from modules.utils.threeD_mesh import load_obj_vertices, load_obj_faces, load_blender_matrix
from modules.utils.constants_synth import ConstantsSynth

BASE        = "/home/ethan_vision/Vision_with_depth/Robot-Vision/data generator/utils/test_export_new_config"
MODEL_PATH  = "/home/ethan_vision/Vision_with_depth/Robot-Vision/estimator/weights/format_3.4/best.pt"
COORDS_FILE = "/home/ethan_vision/Vision_with_depth/Robot-Vision/estimator/model/coords/format_3/coords.json"
MESH_FILE   = "/home/ethan_vision/Vision_with_depth/Robot-Vision/estimator/model/spacecraft.obj"
Z_MAX       = 1.6

# from the accepted-frames analysis
WINS = ["000009", "000017", "000032", "000064", "000068"]
REGS = ["000027", "000028", "000066", "000091"]

y = yolo.YOLODetect(MODEL_PATH)
p = pnp.PoseSolver(); p.initialize(COORDS_FILE, y.get_class_names())
a = error_analyzer.Analyzer()
verts = load_obj_vertices(MESH_FILE)
faces = load_obj_faces(MESH_FILE)

def analyze(frame_id):
    img = cv2.imread(f"{BASE}/images/{frame_id}.png")
    depth_map = depth.load_depth_exr(f"{BASE}/depth/{frame_id}.exr")
    R_gt, t_gt = load_blender_matrix(f"{BASE}/transformation_matrices/{frame_id}.txt")

    classes, kpts, kconf, bboxes, _ = y.run_inference(img)
    ok, rvec, tvec, *_ = p.format_multi_class_keypoints_and_solve_pose(kpts, classes, kpts_conf=kconf)
    R_pnp, _ = cv2.Rodrigues(rvec)

    cloud = depth.bbox_to_cloud(depth_map, bboxes[0], cam_mat=ConstantsSynth.cam_mat,
                                depth_scale=1.0, z_max=Z_MAX, isolate_object=True)
    R_icp, t_icp, fit, rmse = depth.icp_refine(R_pnp, tvec, verts, faces, cloud, mesh_offset=None)

    rot_pnp = a.getRotationError(R_pnp, R_gt)
    rot_icp = a.getRotationError(R_icp, R_gt)

    # depth-consistency residual of the ICP pose (observed cloud vs mesh at that pose)
    resid, inlier = depth.depth_consistency(R_icp, t_icp, verts, faces, cloud)
    return rot_pnp, rot_icp, fit, resid, inlier

print(f"{'frame':<9}{'grp':<5}{'rot_pnp':>9}{'rot_icp':>9}{'fitness':>9}{'residual_mm':>13}{'inlier':>9}")
rows = []
for grp, frames in [("WIN", WINS), ("REG", REGS)]:
    for f in frames:
        rp, ri, fit, resid, inlier = analyze(f)
        rows.append((grp, resid))
        rm = resid * 1000 if np.isfinite(resid) else float("inf")
        print(f"{f:<9}{grp:<5}{rp:>9.2f}{ri:>9.2f}{fit:>9.3f}{rm:>13.2f}{inlier:>9.2%}")

win_r = [r for g, r in rows if g == "WIN" and np.isfinite(r)]
reg_r = [r for g, r in rows if g == "REG" and np.isfinite(r)]
print("\n--- separation check ---")
print(f"WIN residual (mm): min {1000*min(win_r):.2f}  max {1000*max(win_r):.2f}  mean {1000*np.mean(win_r):.2f}")
print(f"REG residual (mm): min {1000*min(reg_r):.2f}  max {1000*max(reg_r):.2f}  mean {1000*np.mean(reg_r):.2f}")
if max(win_r) < min(reg_r):
    print(f"CLEAN SEPARATION: a residual threshold between {1000*max(win_r):.2f} and {1000*min(reg_r):.2f} mm splits them.")
else:
    print("OVERLAP: residual does not cleanly separate wins from regressions.")
