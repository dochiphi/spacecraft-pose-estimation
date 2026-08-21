# Spacecraft 6-DoF Pose Estimation — Gated Depth-ICP Pipeline

A 6-DoF pose estimation pipeline for a symmetric, non-cooperative spacecraft
mock-up, built for autonomous robotic grasping. Combines YOLO keypoint
detection, multi-face PnP, and a gated depth-ICP refinement stage, targeting
deployment on a Jetson Orin Nano with an Intel RealSense D435i.

This repository builds on an original YOLO + PnP pipeline by
[Sabal Dahal](https://github.com/sabaldahal/Robot-Vision), extending it with
depth-based pose refinement, a ground-truth-free gating mechanism, symmetry
and pose-flip analysis, compute optimization for embedded deployment, and
detector retraining.

## What this pipeline does
RGB frame
└─ YOLO keypoint detection (4 face classes, 6 keypoints each)
└─ detection cleanup (per-class dedup + impossible-pair filter)
└─ multi-face PnP → initial 6-DoF pose
└─ gated depth branch:
depth crop → point cloud → voxel downsample
→ DBSCAN isolation → lab ICP (rotation) → gate check
- accepted → output = ICP rotation + PnP translation
- rejected → output = PnP pose unchanged
- 
PnP recovers an initial pose from 2D-3D keypoint correspondences. A gated
ICP stage then refines **rotation only** against the observed depth cloud,
but only when a calibrated, ground-truth-free gate judges the refinement
trustworthy — translation is always taken from PnP.

## Key results

- **Gated ICP** reduces mean rotation error by 52% on moderate-error frames
  (12.58° → 6.02°, n=312) while leaving already-accurate poses essentially
  untouched (2.7% worsened by >1°), evaluated on 2168 in-envelope synthetic
  frames.
- **Detector retraining** on an expanded synthetic set cut mean PnP rotation
  error from 14.63° to 5.63° on held-out test frames, before any depth
  refinement — improving the pose baseline directly.
- **Compute**: the depth branch was optimized from an unusable ~2.3 s/frame
  to a bounded 45–60 ms/frame (RTX 3070), via voxel-downsampling and a
  capped ICP iteration count, with no loss of accuracy.
- **Key finding**: single-view depth cannot resolve certain symmetry-induced
  pose ambiguities ("flips") — the wrong pose fits the observed surface as
  well as the correct one. The pipeline detects and flags these cases rather
  than guessing, and the analysis traces two distinct flip mechanisms to
  their sources in detector and keypoint design.

Full methodology, evidence, and evaluation are in the project report; a
step-by-step operating guide is in the handover manual (see below).

## Repository layout

| Path | Contents |
|---|---|
| `estimator/solver/modules/utils/` | Core pipeline: `depth_v2.py` (gated refinement), `depth.py` (lab ICP), `yolo.py` (detection + fixes), `pnp.py`, calibration and metrics tooling |
| `estimator/solver/` | Entry points (`pose.py`), evaluation scripts (`run_metrics.py`, `ab_alias_smoke.py`), figure generation (`icp_smoke_test.py`, `visualize_icp.py`), retraining tooling (`coco_to_yolo.py`, `split_dataset.py`) |
| `estimator/weights/` | Trained detector weights (original and retrained) |
| `data generator/` | Blender-based synthetic RGB-D dataset generator |
| `TRAIN/` | Detector training configs and dataset splits |
| `estimator/solver/archive/`, `archive_kit/` | Superseded scripts and configs, kept for reproducibility |

See the handover manual for exact commands to run inference, reproduce the
evaluation numbers, regenerate datasets, and retrain the detector.

## Status

Pipeline design, gate calibration, and evaluation are complete and validated
on synthetic data. Detector retraining has been performed once (original
keypoint layout, expanded distance/viewpoint range) with measured
improvement. **Not yet done:** retraining with a redistributed keypoint
layout (to remove a known keypoint-placement pose-flip), on-device Jetson
benchmarking, and real-sensor (RealSense) validation — all synthetic-only
results should be read with that scope in mind.

## Requirements

Python 3, with `ultralytics`, `opencv-python`, `open3d`, `numpy<2`, `scipy`.
Synthetic data generation requires Blender 5.0.
