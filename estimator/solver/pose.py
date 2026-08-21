# Pose estimation: YOLO + PnP, with optional gated depth+ICP refinement.
#
#   PnP only:                python3 pose.py -i 000017.png
#   With gated refinement:   python3 pose.py -i 000017.png --depth
#
# Gate is ground-truth-free: ICP accepted only if it registers well and moves
# the pose by a bounded amount, rejecting aliases and sparing good poses.
# Coplanar-flip frames are FLAGGED ambiguous (not resolved) per validated finding.

import os
import argparse
import json
import cv2
import numpy as np

from modules.utils import yolo, pnp, depth, error_analyzer
from modules.utils.threeD_mesh import (
    load_obj_vertices, load_obj_faces, load_blender_matrix)
from modules.utils.constants_synth import ConstantsSynth
from modules.utils.constants import Constants
from modules.utils import depth_v2 as dv2

REPO = "/home/ethan_vision/Vision_with_depth/Robot-Vision"
EST  = f"{REPO}/estimator"

parser = argparse.ArgumentParser(description="Pose estimation (PnP, optional gated depth+ICP)")
parser.add_argument('-m', '--modelformat', type=str, default='format_3.4')
parser.add_argument('-c', '--coordsformat', type=str, default='format_3')
parser.add_argument('-t', '--testdir', type=str,
                    default=f"{REPO}/data generator/utils/test_export_close_300")
parser.add_argument('-i', '--image', type=str, default='000000.png')
parser.add_argument('--depth', action='store_true', help='enable gated depth+ICP refinement')
parser.add_argument('--synth', action='store_true', default=True,
                    help='use synthetic intrinsics for the depth cloud')
args = parser.parse_args()

img_name    = os.path.splitext(args.image)[0]
img_path    = os.path.join(args.testdir, f'images/{args.image}')
matrix_path = os.path.join(args.testdir, f'transformation_matrices/{img_name}.txt')
depth_path  = os.path.join(args.testdir, f'depth/{img_name}.exr')

coords_file = f"{EST}/model/coords/{args.coordsformat}/coords.json"
model_path  = f"{EST}/weights/{args.modelformat}/best.pt"
mesh_file   = f"{EST}/model/spacecraft.obj"

# --- depthkit_v2 setup (build once) ---
KITDIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modules", "utils")
ctx      = dv2.ModelContext(mesh_file)
aliases, _ = dv2.load_alias_json(os.path.join(KITDIR, "alias.json"))
gatesfile = os.environ.get("DEPTHKIT_GATES", "gates_close.json")
gates    = json.load(open(os.path.join(KITDIR, gatesfile)))
kp3d     = json.load(open(os.path.join(KITDIR, "keypoints3d.json")))
kptord   = json.load(open(os.path.join(KITDIR, "kpt_order.json")))
print(f"[depthkit_v2] ctx diam={ctx.diameter:.3f}m  aliases={len(aliases)}  "
      f"gates={gatesfile} z=[{gates['z_min']},{gates['z_max']}]  kp3d={len(kp3d)}")

frame = cv2.imread(img_path)
yoloinstance = yolo.YOLODetect(model_path)
pnpinstance = pnp.PoseSolver()
pnpinstance.initialize(coords_file, yoloinstance.get_class_names())

classes, kpts, kptsconf, bboxes, bboxesconf = yoloinstance.run_inference(frame)

if args.modelformat.startswith('format_2'):
    success, rvec, tvec, object_points, image_points = \
        pnpinstance.format_single_class_keypoints_and_solve_pose(kpts)
else:
    success, rvec, tvec, object_points, image_points = \
        pnpinstance.format_multi_class_keypoints_and_solve_pose(kpts, classes, kpts_conf=kptsconf)

if not success:
    print("failed")
    raise SystemExit

R_pnp, _ = cv2.Rodrigues(rvec)
R_out, t_out = R_pnp, tvec
used_icp = False

# --- optional gated depth+ICP refinement ---
if args.depth:
    if not os.path.exists(depth_path):
        print(f"depth not found ({depth_path}); skipping refinement")
    else:
        depth_map = depth.load_depth_exr(depth_path)

        cm = np.asarray(ConstantsSynth.cam_mat if args.synth else Constants.cam_mat)
        K = (float(cm[0, 0]), float(cm[1, 1]), float(cm[0, 2]), float(cm[1, 2]))

        T_pnp = np.eye(4)
        T_pnp[:3, :3] = R_pnp
        T_pnp[:3, 3] = np.asarray(t_out).ravel()

        det2d = {}
        for di, cid in enumerate(classes):
            face = yoloinstance.get_class_names()[int(cid)]
            if face not in kptord:
                continue
            for idx, name in enumerate(kptord[face]):
                if idx >= len(kpts[di]):
                    break
                det2d[name] = (float(kpts[di][idx][0]),
                               float(kpts[di][idx][1]),
                               float(kptsconf[di][idx]))

        res = dv2.alias_hypothesis_refine(depth_map, K, tuple(bboxes[0]), T_pnp,
                                          ctx, gates, aliases=aliases,
                                          det2d=det2d, kp3d=kp3d)

        R_out = res["T"][:3, :3]
        t_out = res["T"][:3, 3].reshape(3, 1)
        used_icp = res["accepted"]
        fit = res["diagnostics"].get("fitness",
                                     res["diagnostics"].get("coarse_fitness", 0.0))
        rot_change = res["diagnostics"].get("pose_move_intra_deg", 0.0)
        print(f"depth+alias: used={used_icp}  hyp={res['hypothesis']}  "
              f"alias_fix={res['alias_correction']}  fitness={fit:.3f}  "
              f"pose_move={rot_change:.2f} deg  reason={res['reason']}  "
              f"ambiguous={res['ambiguous']}")

# --- error analysis vs ground truth (if available) ---
if os.path.exists(matrix_path):
    R_gt, t_gt = load_blender_matrix(matrix_path)
    analyzer = error_analyzer.Analyzer()
    rot_pnp = analyzer.getRotationError(R_pnp, R_gt)
    tr_pnp  = analyzer.getTranslationError(tvec, t_gt)
    rot_out = analyzer.getRotationError(R_out, R_gt)
    tr_out  = analyzer.getTranslationError(t_out, t_gt)
    print(f"Rotation error    PnP {rot_pnp:.3f}  ->  out {rot_out:.3f} deg")
    print(f"Translation error PnP {tr_pnp:.4f}  ->  out {tr_out:.4f} m")
else:
    print("no GT matrix; pose computed without error analysis")
    rvec_out, _ = cv2.Rodrigues(R_out)
    print("rvec:", rvec_out.ravel(), "tvec:", np.asarray(t_out).ravel())
