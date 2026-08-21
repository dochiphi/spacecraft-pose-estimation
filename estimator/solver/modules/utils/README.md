# depthkit_v2

Successor layer for the depth-integrated 6-DoF pose pipeline (YOLO keypoints ->
PnP -> gated ICP), built around the finding that the core failure mode is
**symmetry aliasing**, not detection confidence. Single-view depth cannot always
separate a symmetric alias from the true pose, so the previous single-hypothesis
gated ICP stays in whichever basin PnP hands it. This package adds explicit
multi-hypothesis alias handling, a deployable gate-calibration path that needs no
flight ground truth, a physics-based D435i noise model, publication-grade metrics,
and per-stage compute profiling.

All modules are validated on synthetic data by `selftest.py` (18/18 checks). What
is **not** covered here is your side of the work: real D435i captures, the actual
spacecraft mesh + keypoint model, external-baseline runs, and on-Jetson timing.

## What is validated vs what you must supply

Validated in-package on synthetic box scenes:
- alias hypothesis refinement recovers injected 180-degree PnP flips (median
  residual < 1 degree; the single-hypothesis `gated` mode does not, confirming
  the mechanism, not ICP, is what fixes flips);
- the D435i axial noise matches the quadratic disparity-space theory on a flat
  plane, with disparity stepping and a stereo occlusion band;
- gate calibration produces an internally consistent `gates.json`;
- metrics, paired bootstrap, temporal detector, and the profiler all run.

You must supply and re-run on real assets:
- fitted `sigma_d_px` and dropout parameters from real captures (see caveats);
- the spacecraft mesh and class-labeled 3D keypoints;
- a real / Cycles-rendered RGB-D evaluation set with independent ground truth;
- external baselines and Jetson benchmarks.

## Replacement map (what supersedes what in the old pipeline)

| Old (depth.py / old eval)            | New (depthkit_v2)                                   | Change |
|--------------------------------------|-----------------------------------------------------|--------|
| `load_depth_exr` -> ICP directly     | insert `d435i_noise.D435iSim` between load and ICP  | evaluate on sensor-realistic depth, not clean EXR |
| assumed `{90,180}` alias set         | `symmetry_scan.py` -> `alias.json`                  | aliases measured from the mesh, not assumed |
| hard-coded gate constants            | `calibrate_gates.py` -> `gates.json`                | gates derived for the specific mesh+sensor, ground-truth-free |
| `gated_icp_refine` (single basin)    | `alias_hypothesis_refine` (multi-hypothesis)        | discrete alias jump + keypoint/render disambiguation |
| `depth_consistency` (self-check)     | `render_compare` (kept `depth_consistency` for A/B) | render-and-compare tiebreak, no circularity at deploy |
| `keep_pnp_translation=True` (always) | `choose_translation` (conditional)                  | ICP translation when bbox is border-clipped or keypoints are few |
| old eval metric block                | `metrics.py` + `eval_v2.py`                          | ADD-S AUC, bootstrap CIs, paired A/B, pnp/gated/alias ablation |

Two semantic points that matter on integration:
- **`pose_move` is now intra-basin** (refined pose vs the chosen hypothesis
  init), not vs raw PnP. The `5 deg < move < 30 deg` window applies only to the
  no-alias basin; an alias correction is justified by the keypoint/render
  disambiguation, so only the upper bound applies to its residual refinement.
- **Translation stays PnP by default but is centroid-preserving**: the PnP
  centroid `p_c = R_pnp c + t_pnp` is held under the output rotation,
  `t_out = p_c - R_out c`. This reduces to `t_pnp` when no alias is applied.

## Install

```
pip install --break-system-packages numpy scipy opencv-python-headless open3d psutil
# optional, only for reading EXR depth if depth.py is not importable:
pip install --break-system-packages OpenEXR
```
Blender-side functions in `blendergen_v2.py` run inside Blender (bpy); its pure
math (`sample_close_range_pose`, `projected_clips_border`) runs anywhere.

## Quickstart (dependency order)

The modules have a build order; later ones consume the outputs of earlier ones.

```
# 0) sanity: everything runs on synthetic data
python selftest.py

# 1) measure the object's rotational aliases  ->  alias.json
python symmetry_scan.py spacecraft.ply --out alias.json --mode axes
#    use --mode so3 if the symmetry axis is not a principal axis

# 2) fit the sensor noise to REAL flat-target captures, then calibrate gates
#    (fit_sigma_d in d435i_noise.py turns per-range flat-target std into sigma_d;
#     save those params to noise.json, then:)
python calibrate_gates.py --mesh spacecraft.ply --alias alias.json \
    --kp3d keypoints3d.json --noise-json noise.json \
    --K fx,fy,cx,cy --wh 848,480 --task-zmax 0.6 --out gates.json

# 3) evaluate with the ablation ladder on your RGB-D set
python eval_v2.py --data eval_set/ --mesh spacecraft.ply \
    --gates gates.json --alias alias.json --modes pnp,gated,alias --out results/
#    add --noise to stress a clean synthetic set with D435i degradation

# 4) profile the runtime branch and extrapolate to Jetson
python profile_depth_branch.py --frames eval_set/ --mesh spacecraft.ply \
    --gates gates.json --reps 5 --cores 6 --budget-ms 100
```

Production call (inside the live pipeline), replacing `gated_icp_refine`:

```python
from depth_v2 import ModelContext, alias_hypothesis_refine, load_alias_json
import json

ctx = ModelContext("spacecraft.ply")
aliases, _ = load_alias_json("alias.json")
gates = json.load(open("gates.json"))

res = alias_hypothesis_refine(
    depth_m, K, bbox, T_pnp, ctx, gates,
    aliases=aliases, det2d=keypoints_2d, kp3d=keypoints_3d,
    icp_fine=my_validated_icp_fine,     # inject the lab ICP; see caveats
    icp_coarse=my_validated_icp_coarse)
# res: T, accepted, hypothesis, alias_correction, ambiguous, reason, diagnostics
```

## Modules

- **depth_v2.py** hub and production entry point. Adapter over the lab `depth.py`
  when importable; otherwise self-contained fallbacks. `ModelContext` builds the
  mesh raycasting scene once; `render_depth` gives camera-frame z; core is
  `alias_hypothesis_refine`. `gated_icp_refine` is kept as the single-hypothesis
  wrapper for drop-in migration.
- **d435i_noise.py** clean depth -> D435i-like depth. Disparity-space Gaussian +
  subpixel quantization (reproduces `sigma_z = z^2 sigma_d / (f B)`), stereo
  occlusion shadow, grazing/material dropout, edge jitter and flying pixels,
  speckle. `fit_sigma_d` calibrates to real captures.
- **symmetry_scan.py** mesh self-similarity -> `alias.json` (axis, angle, chamfer
  score, rotation matrix, min alias angle). `axes` and `so3` modes.
- **calibrate_gates.py** ground-truth-free gates. Closed forms for z-range and
  pose_move bounds; Monte Carlo (with the noise model) for the fitness threshold
  as the 5th percentile of correct-pose fitness. Writes full provenance.
- **metrics.py** rotation/translation error, SPEED score, ADD and ADD-S with AUC,
  bootstrap CIs, and a paired bootstrap for A/B on the same frames.
- **eval_v2.py** harness consuming gates + aliases + noise, running the
  `pnp / gated / alias` ablation with per-frame CSV and a summary with CIs and
  paired tests. Documented dataset schema at the top of the file.
- **profile_depth_branch.py** per-stage timing of the whole branch (not ICP
  alone), warmup + repeats + p50/p90/p99/max, memory, covariates, core pinning,
  and a Jetson CPU extrapolation.
- **temporal_check.py** ground-truth-free alias-jump detector for pose streams;
  standalone now, folds into Build 4.
- **blendergen_v2.py** add-on functions for the existing Blender generator
  (varied sun, Earth backgrounds, close-range clipped-view sampling, roughness
  jitter). UNTESTED without bpy.
- **synth.py** synthetic box scenes for the self-tests; not an evaluation set.
- **selftest.py** runs all of the above end-to-end.

## Integration caveats (read before quoting any number)

1. **The fallback ICP is not your validated ICP.** `icp_fine_fallback` /
   `icp_coarse_fallback` are coarse-to-fine point-to-plane with HPR and a fixed
   seed, close in spirit to the lab `icp_refine` but not identical. For any
   result that will go in the thesis, inject the validated implementation via the
   `icp_fine` / `icp_coarse` arguments so the fitness scale and refinement match
   what was validated.
2. **`sigma_d_px` and the dropout parameters are placeholders.** The 0.08 px
   default and the grazing/speckle rates must be fitted to real D435i captures of
   the mockup at several ranges (`fit_sigma_d`) before the noise model is
   quantitatively meaningful. For exact parity, push frames through
   librealsense's own post-processing via the pyrealsense2 software-device API.
3. **The EXR loader may need adapting to your GT schema.** `eval_v2.load_depth`
   tries `depth.load_depth_exr`, then OpenEXR (`Depth.V`), then OpenCV. If lab
   ground truth is stored differently (pose convention, units, channel names),
   adapt that one function; the rest is schema-independent. Confirm the depth is
   camera-frame z in meters and poses are `cam_T_obj`.
4. **Fitness cannot separate true-symmetry aliases; keypoints must.** On the box,
   calibration reports `alias_p95 > correct_p5`: aliases reach high fitness
   because they are geometrically identical. Class-labeled keypoints are the
   disambiguator, so `alias_hypothesis_refine` degrades to guesswork if keypoints
   are absent or unreliable, exactly the frames where `render_compare` and the
   ambiguity flag matter. Trust the `ambiguous` flag downstream.
5. **`blendergen_v2.py` is untested.** No bpy in the build environment; review the
   node/light API against your live Blender 5.0 generator before a large run.
6. **Circular evaluation.** For synthetic evaluation, the observed depth must come
   from an independent renderer (Blender Cycles), not from the same raycaster used
   inside `render_compare`, or the metric is inflated. At deployment the observed
   depth is the sensor, so there is no circularity.
7. **100 frames is too small and single-seed.** The gate sweep and final numbers
   need a few hundred frames with confidence intervals (now provided) and, for
   publication, external baselines and real images.

## Hand-off checklist

- [ ] run `symmetry_scan.py` on the real spacecraft mesh, sanity-check the aliases
- [ ] capture flat-target depth at 3-4 ranges, run `fit_sigma_d`, save `noise.json`
- [ ] provide class-labeled `keypoints3d.json` matching the YOLO keypoint classes
- [ ] run `calibrate_gates.py`; review `gates.json` provenance blocks
- [ ] inject the validated ICP into `alias_hypothesis_refine`
- [ ] build a Cycles RGB-D eval set + real D435i captures with Kinova FK ground truth
- [ ] run `eval_v2.py` with `--modes pnp,gated,alias`; the ablation ladder is the core table
- [ ] run `profile_depth_branch.py`; confirm the branch fits the 10 Hz close-range budget
