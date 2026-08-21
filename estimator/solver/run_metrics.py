# run_metrics.py — ADD-S / AUC for PnP vs locked gated pipeline, in-envelope.
import numpy as np, json, cv2, sys, os, glob
from modules.utils import yolo, pnp, depth, metrics
from modules.utils import depth_v2 as dv2
from modules.utils.threeD_mesh import load_obj_vertices, load_obj_faces, load_blender_matrix
from modules.utils.constants_synth import ConstantsSynth
from modules.utils.d435i_noise import D435iSim, params_from_json, D435iParams

import json
TEST_ONLY = os.environ.get("TEST_ONLY") == "1"
test_frames = set(json.load(open("/home/ethan_vision/Vision_with_depth/Robot-Vision/TRAIN/dataset_3000/test_frames.json"))) if TEST_ONLY else None

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
HOME="/home/ethan_vision"
BASE=os.environ.get("BASE", f"{HOME}/Vision_with_depth/Robot-Vision/data generator/utils/test_export_05_60_3000")
KIT=f"{HOME}/Vision_with_depth/Robot-Vision/estimator/solver/modules/utils"
MESH=f"{HOME}/Vision_with_depth/Robot-Vision/estimator/model/spacecraft.obj"
CM=np.asarray(ConstantsSynth.cam_mat); K=(CM[0,0],CM[1,1],CM[0,2],CM[1,2])

MODEL=os.environ.get("MODEL","/home/ethan_vision/Vision_with_depth/Robot-Vision/estimator/weights/retrained_3000/best.pt")
print("model:", MODEL)
y=yolo.YOLODetect(MODEL)
p=pnp.PoseSolver(); p.initialize(f"{HOME}/Vision_with_depth/Robot-Vision/estimator/model/coords/format_3/coords.json", y.get_class_names())
ctx=dv2.ModelContext(MESH); verts=load_obj_vertices(MESH); faces=load_obj_faces(MESH)
aliases,_=dv2.load_alias_json(f"{KIT}/alias.json"); gates=json.load(open(f"{KIT}/gates_final.json"))
kp3d=json.load(open(f"{KIT}/keypoints3d.json")); kptord=json.load(open(f"{KIT}/kpt_order.json"))
npar=params_from_json(json.load(open(f"{KIT}/noise.json")))

# mesh points for ADD-S (subsample for speed); diameter for AUC threshold
mpts=np.asarray(verts, float)
if len(mpts)>2000:
    mpts=mpts[np.random.RandomState(0).choice(len(mpts),2000,replace=False)]
diam=float(np.linalg.norm(mpts.max(0)-mpts.min(0)))
print("mesh pts for ADD-S:",len(mpts),"diameter %.3f m"%diam)

def auc_ci(vals, thr, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed)
    v = np.asarray(vals); n = len(v)
    boots = np.array([metrics.auc_of_metric(v[rng.randint(0, n, n)], thr)
                      for _ in range(n_boot)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

Z_LO,Z_HI=0.21,0.53
adds_pnp=[]; adds_gat=[]; rp=[]
rot_gat=[]; tr_pnp=[]; tr_gat=[]

imgs = sorted(glob.glob(f"{BASE}/images/*.png"))
if LIMIT: imgs = imgs[:LIMIT]
for img in imgs:
    name=os.path.splitext(os.path.basename(img))[0]
    if test_frames is not None and name not in test_frames: continue
    gt=f"{BASE}/transformation_matrices/{name}.txt"; dep=f"{BASE}/depth/{name}.exr"
    if not (os.path.exists(gt) and os.path.exists(dep)): continue
    Rg,tg=load_blender_matrix(gt)
    z=float(np.asarray(tg).ravel()[2])
    if not (Z_LO<=z<=Z_HI): continue
    Tg=np.eye(4); Tg[:3,:3]=Rg; Tg[:3,3]=np.asarray(tg).ravel()
    frame=cv2.imread(img); classes,kpts,kconf,bboxes,_=y.run_inference(frame)
    if len(bboxes)==0: continue
    ok,rvec,tvec,*_=p.format_multi_class_keypoints_and_solve_pose(kpts,classes,kpts_conf=kconf)
    if not ok: continue
    R,_=cv2.Rodrigues(rvec); Tp=np.eye(4); Tp[:3,:3]=R; Tp[:3,3]=np.asarray(tvec).ravel()
    # locked gated pipeline (noisy depth, lab-ICP default)
    d=depth.load_depth_exr(dep)
    pp=D435iParams(**{**npar.__dict__}); pp.fx,pp.fy=K[0],K[1]
    d=D435iSim(pp,seed=hash(name)&0xffff,cx=K[2],cy=K[3])(d)
    det2d={}
    for di,cid in enumerate(classes):
        f=y.get_class_names()[int(cid)]
        if f in kptord:
            for idx,nm in enumerate(kptord[f]):
                if idx<len(kpts[di]): det2d[nm]=(float(kpts[di][idx][0]),float(kpts[di][idx][1]),float(kconf[di][idx]))
    res=dv2.alias_hypothesis_refine(d,K,tuple(bboxes[0]),Tp,ctx,gates,aliases=aliases,det2d=det2d,kp3d=kp3d)
    Tgat=res["T"]
    adds_pnp.append(metrics.adds_metric(mpts,Tg,Tp))
    adds_gat.append(metrics.adds_metric(mpts,Tg,Tgat))
    rp.append(metrics.rotation_error_deg(Rg,R))
    Rgat=Tgat[:3,:3]; tgat=Tgat[:3,3].reshape(3,1)
    rot_gat.append(metrics.rotation_error_deg(Rg,Rgat))
    tr_pnp.append(metrics.translation_error_m(np.asarray(tg).ravel(), np.asarray(tvec).ravel()))
    tr_gat.append(metrics.translation_error_m(np.asarray(tg).ravel(), tgat.ravel()))
adds_pnp=np.array(adds_pnp); adds_gat=np.array(adds_gat); rp=np.array(rp)
rot_gat=np.array(rot_gat); tr_pnp=np.array(tr_pnp); tr_gat=np.array(tr_gat)
n=len(adds_pnp); thr=0.1*diam
auc_p=metrics.auc_of_metric(adds_pnp,thr); auc_g=metrics.auc_of_metric(adds_gat,thr)
ci_p=auc_ci(adds_pnp,thr); ci_g=auc_ci(adds_gat,thr)
print(f"\n=== ROTATION error (deg), n={n} ===")
print(f"PnP    mean {rp.mean():.2f}  median {np.median(rp):.2f}")
print(f"Gated  mean {rot_gat.mean():.2f}  median {np.median(rot_gat):.2f}")
print(f"=== TRANSLATION error (mm), n={n} ===")
print(f"PnP    mean {tr_pnp.mean()*1000:.2f}  median {np.median(tr_pnp)*1000:.2f}")
print(f"Gated  mean {tr_gat.mean()*1000:.2f}  median {np.median(tr_gat)*1000:.2f}")
print(f"\nin-envelope frames: {n}  |  ADD-S AUC threshold = 0.1*diam = {thr*1000:.1f} mm")
print(f"ADD-S AUC     PnP   {auc_p:.4f}  CI {ci_p}")
print(f"ADD-S AUC     Gated {auc_g:.4f}  CI {ci_g}")
print(f"ADD-S median mm     PnP {np.median(adds_pnp)*1000:.2f}  Gated {np.median(adds_gat)*1000:.2f}")
print(f"acc@10%diam         PnP {metrics.accuracy_at(adds_pnp,thr):.3f}  Gated {metrics.accuracy_at(adds_gat,thr):.3f}")

mod=(rp>5)&(rp<30)
if mod.sum():
    print(f"\n--- moderate-error frames (PnP rot 5-30 deg, n={int(mod.sum())}) ---")
    print(f"ROT   PnP mean {rp[mod].mean():.2f}  Gated mean {rot_gat[mod].mean():.2f}  (median {np.median(rp[mod]):.2f} -> {np.median(rot_gat[mod]):.2f})")
    print(f"TRAN  PnP mean {tr_pnp[mod].mean()*1000:.2f}  Gated mean {tr_gat[mod].mean()*1000:.2f} mm")
    print(f"ADD-S AUC     PnP {metrics.auc_of_metric(adds_pnp[mod],thr):.4f}  Gated {metrics.auc_of_metric(adds_gat[mod],thr):.4f}")
    print(f"ADD-S median mm  PnP {np.median(adds_pnp[mod])*1000:.2f}  Gated {np.median(adds_gat[mod])*1000:.2f}")
    print(f"acc@10%diam      PnP {metrics.accuracy_at(adds_pnp[mod],thr):.3f}  Gated {metrics.accuracy_at(adds_gat[mod],thr):.3f}")
else:
    print("\nno moderate-error frames in this slice (expected on a small LIMIT)")
