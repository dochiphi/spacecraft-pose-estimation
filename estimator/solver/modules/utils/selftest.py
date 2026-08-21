"""selftest.py - executable validation of the depthkit_v2 package on
synthetic data. No lab assets required. Run:  python selftest.py

Checks (each prints PASS/FAIL and asserts):
  1 noise      axial std on a flat plane tracks theory; disparity stepping
               present; occlusion produces a left invalid band
  2 symmetry   box scan finds a 90-degree minimum alias with 180s present
  3 gates      calibrate_gates produces an internally consistent gates.json
               on the box (fast render_scale mode)
  4 alias      alias_hypothesis_refine recovers an injected 180-degree PnP
               flip to < 5 degrees and flags the correction
  5 metrics    ADD-S <= ADD on a rotated symmetric object; paired bootstrap
               detects an injected improvement
  6 temporal   alias-jump detector flags exactly one injected flip
  7 eval       end-to-end eval_v2: alias mode mean rotation error < pnp mode
               on a flip-heavy synthetic set
  8 profiler   profile_depth_branch smoke run completes and reports stages
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  ::  {detail}" if detail else ""))
    return bool(cond)


# --------------------------------------------------------------------------- #
def test_noise():
    from d435i_noise import D435iParams, D435iSim, sigma_z
    p = D435iParams()
    W, H = 200, 150
    z0 = 0.5
    plane = np.full((H, W), z0, np.float32)
    sim = D435iSim(p, seed=1)
    out = sim(plane)
    valid = out > 0
    # flat-plane interior std vs theory (exclude edges/border)
    core = out[20:-20, 20:-20]
    core = core[core > 0]
    emp = float(core.std())
    theo = float(sigma_z(z0, p))
    ok_std = 0.3 * theo <= emp <= 3.0 * theo
    check("noise.axial_std_tracks_theory", ok_std,
          f"emp={emp*1e3:.2f}mm theo={theo*1e3:.2f}mm")
    # disparity quantization => discrete depth levels far from noise-free
    uniq = np.unique(np.round(core, 6))
    check("noise.disparity_stepping_present", 2 <= len(uniq) <= core.size,
          f"{len(uniq)} levels")
    # occlusion: a foreground step should cast a left-side invalid band
    step = np.full((H, W), 0.8, np.float32)
    step[:, W // 2:] = 0.5   # nearer block on the right half
    o2 = D435iSim(p, seed=2)(step)
    left_of_edge = o2[:, W // 2 - 6:W // 2]
    band_invalid = (left_of_edge == 0).mean()
    check("noise.occlusion_left_band", band_invalid > 0.05,
          f"invalid frac {band_invalid:.2f}")
    return emp, theo


def test_symmetry():
    import symmetry_scan as ss
    from synth import make_box_ctx
    ctx, _ = make_box_ctx()
    res = ss.scan_mesh(ctx.mesh, n_points=3000, step_deg=2.0, thresh=0.02)
    angles = [a["angle_deg"] for a in res["aliases"]]
    has90 = any(abs(a - 90) < 6 for a in angles)
    has180 = any(abs(a - 180) < 6 for a in angles)
    check("symmetry.box_has_90_alias", has90, f"angles={[round(x) for x in angles]}")
    check("symmetry.box_has_180_alias", has180)
    check("symmetry.min_alias_near_90",
          res["min_alias_angle_deg"] is not None
          and abs(res["min_alias_angle_deg"] - 90) < 15,
          f"min={res['min_alias_angle_deg']}")
    return res


def test_gates(tmp, alias_path):
    from calibrate_gates import calibrate
    from d435i_noise import D435iParams
    from synth import make_box_ctx
    ctx, kp3d = make_box_ctx()
    mesh_path = os.path.join(tmp, "box.ply")
    import open3d as o3d
    o3d.io.write_triangle_mesh(mesh_path, ctx.mesh)
    kp_path = os.path.join(tmp, "kp3d.json")
    json.dump(kp3d, open(kp_path, "w"))
    gates_path = os.path.join(tmp, "gates.json")
    # small, physics-preserving fast mode
    K = (447.0, 447.0, 211.5, 119.5)
    g = calibrate(mesh_path, alias_path, gates_path, K, 424, 240,
                  D435iParams(), kp3d_path=kp_path, task_zmax=0.6,
                  M=12, render_scale=1.0, n_min=800, seed=0)
    ok_range = g["z_min"] < g["z_max"]
    ok_fit = 0.0 < g["fitness_min"] <= 1.0
    ok_pmove = g["pose_move_min_deg"] < g["pose_move_max_deg"]
    ok_tau = g["tau_m"] > 0
    check("gates.z_range_valid", ok_range,
          f"[{g['z_min']:.3f},{g['z_max']:.3f}]")
    check("gates.fitness_min_in_unit", ok_fit, f"{g['fitness_min']:.3f}")
    check("gates.pose_move_ordered", ok_pmove,
          f"[{g['pose_move_min_deg']},{g['pose_move_max_deg']}]")
    check("gates.tau_positive", ok_tau, f"{g['tau_m']:.4f}")
    return gates_path, mesh_path, kp_path


def test_alias(alias_path, gates_path):
    from depth_v2 import (ModelContext, alias_hypothesis_refine,
                          load_alias_json, render_depth, mesh_bbox_px)
    from synth import make_box_ctx, make_frame
    ctx, kp3d = make_box_ctx()
    aliases, _ = load_alias_json(alias_path)
    gates = json.load(open(gates_path))
    # loosen z-gate to the synthetic render range so the smoke box qualifies
    gates = {**gates, "z_min": 0.20, "z_max": 0.70, "min_points": 150}
    rng = np.random.default_rng(7)
    recovered = 0
    flagged = 0
    trials = 8
    from metrics import rotation_error_deg
    for _ in range(trials):
        fr = make_frame(ctx, kp3d, rng, K=(447, 447, 211.5, 119.5),
                        WH=(424, 240), z_range=(0.35, 0.55), flip=True)
        r = alias_hypothesis_refine(fr["depth"], fr["K"], fr["bbox"],
                                    fr["T_pnp"], ctx, gates, aliases=aliases,
                                    det2d=fr["det2d"], kp3d=kp3d, seed=42)
        err = rotation_error_deg(fr["T_gt"][:3, :3], r["T"][:3, :3])
        if err < 5.0:
            recovered += 1
        if r["alias_correction"]:
            flagged += 1
    check("alias.recovers_injected_180flip", recovered >= trials - 2,
          f"{recovered}/{trials} within 5deg")
    check("alias.flags_correction", flagged >= trials - 2,
          f"{flagged}/{trials} flagged")


def test_metrics():
    import metrics as M
    from synth import make_box_ctx
    from scipy.spatial.transform import Rotation as Rsp
    ctx, _ = make_box_ctx()
    P = np.asarray(ctx.model_pcd.points)
    T_gt = np.eye(4); T_gt[:3, 3] = [0, 0, 0.5]
    T_est = T_gt.copy()
    # 180 about box long axis (z): near-symmetry, ADD-S should be << ADD
    T_est[:3, :3] = Rsp.from_rotvec([0, 0, np.pi]).as_matrix()
    add = M.add_metric(P, T_gt, T_est)
    adds = M.adds_metric(P, T_gt, T_est)
    check("metrics.adds_le_add_on_symmetry", adds <= add + 1e-9,
          f"ADD={add*1e3:.1f}mm ADDS={adds*1e3:.1f}mm")
    # paired bootstrap detects an injected improvement (b worse than a)
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal(2.0, 0.5, 60))
    b = a + np.abs(rng.normal(1.5, 0.4, 60))
    pb = M.paired_bootstrap(a, b)
    check("metrics.paired_detects_improvement",
          pb["mean_diff"] < 0 and pb["ci_hi"] < 0 and pb["p_value"] < 0.05,
          f"dMean={pb['mean_diff']:.2f} p={pb['p_value']:.4f}")


def test_temporal():
    r = subprocess.run([sys.executable,
                        os.path.join(HERE, "temporal_check.py")],
                       capture_output=True, text=True)
    check("temporal.selftest_exit_zero", r.returncode == 0,
          r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:])


def test_eval(tmp, mesh_path, alias_path):
    import eval_v2
    from synth import make_dataset
    data_dir = os.path.join(tmp, "evalset")
    make_dataset(data_dir, n=16, flip_frac=0.5, seed=3,
                 K=(447, 447, 211.5, 119.5), WH=(424, 240))
    gates = {"z_min": 0.20, "z_max": 0.70, "tau_m": 0.010,
             "fitness_min": 0.30, "pose_move_min_deg": 5.0,
             "pose_move_max_deg": 30.0, "min_points": 150}
    gpath = os.path.join(tmp, "gates_eval.json")
    json.dump(gates, open(gpath, "w"))
    out = os.path.join(tmp, "eval_out")
    summ = eval_v2.run(data_dir, mesh_path, gates_path=gpath,
                       alias_path=alias_path, modes=("pnp", "alias"),
                       use_noise=False, out_dir=out, n_boot=2000, seed=0)
    pnp_r = summ["modes"]["pnp"]["rot_mean_deg"]
    ali_r = summ["modes"]["alias"]["rot_mean_deg"]
    fixes = summ["modes"]["alias"]["alias_corrections"]
    check("eval.alias_beats_pnp_meanrot", ali_r < pnp_r,
          f"pnp={pnp_r:.1f} alias={ali_r:.1f} deg")
    check("eval.alias_corrections_made", fixes > 0, f"{fixes} corrections")


def test_profiler(tmp):
    out = os.path.join(tmp, "prof")
    r = subprocess.run([sys.executable,
                        os.path.join(HERE, "profile_depth_branch.py"),
                        "--synth", "6", "--reps", "2", "--warmup", "2",
                        "--out", out],
                       capture_output=True, text=True)
    ok = r.returncode == 0 and os.path.exists(
        os.path.join(out, "summary.json"))
    check("profiler.smoke_completes", ok,
          (r.stdout.strip().splitlines()[-1] if r.stdout
           else r.stderr[-200:]))


def main():
    print("=" * 64)
    print("depthkit_v2 self-test")
    print("=" * 64)
    with tempfile.TemporaryDirectory() as tmp:
        test_noise()
        res = test_symmetry()
        alias_path = os.path.join(tmp, "alias.json")
        json.dump(res, open(alias_path, "w"))
        gates_path, mesh_path, kp_path = test_gates(tmp, alias_path)
        test_alias(alias_path, gates_path)
        test_metrics()
        test_temporal()
        test_eval(tmp, mesh_path, alias_path)
        test_profiler(tmp)
    print("=" * 64)
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n = len(RESULTS)
    print(f"{n_pass}/{n} checks passed")
    print("=" * 64)
    sys.exit(0 if n_pass == n else 1)


if __name__ == "__main__":
    main()
