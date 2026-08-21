"""capture_noise.py - fit the D435i axial-noise model to real captures.

Two subcommands, run the first once per range, the second once at the end:

  measure : point the camera fronto-parallel at a flat matte target, run this,
            it captures N frames, computes the per-pixel TEMPORAL depth std over
            a central patch (the random axial noise the model injects), and
            appends one (range, std) sample to noise_samples.json.

  fit     : reads all samples, fits sigma_d_px, and writes noise.json that
            d435i_noise / calibrate_gates / eval_v2 consume.

Why temporal std, not spatial: temporal std isolates random per-frame noise;
spatial std across the patch would also include surface flatness and any tilt.
Keep the target flat and the camera square to it so the mean-depth read is the
true range.

Depends on pyrealsense2 for capture, and on d435i_noise.py (same folder) for fit.
Run at the SAME depth resolution you will deploy at (848x480 recommended; it
matches the model defaults).

Examples:
  python capture_noise.py measure --tag r030   # target ~0.30 m away
  python capture_noise.py measure --tag r040
  python capture_noise.py measure --tag r050
  python capture_noise.py measure --tag r060
  python capture_noise.py fit --out noise.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np

SAMP = "noise_samples.json"
BASELINE_M = 0.050  # D435i stereo baseline, fixed ~50 mm


def _load_samples():
    return json.load(open(SAMP)) if os.path.exists(SAMP) else {"samples": []}


def measure(args):
    try:
        import pyrealsense2 as rs
    except Exception:
        sys.exit("pyrealsense2 not installed. Try:  pip install pyrealsense2\n"
                 "If that fails, install the librealsense SDK first and confirm "
                 "the camera with  realsense-viewer.")
    W, H, FPS = args.width, args.height, 30
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    profile = pipe.start(cfg)
    try:
        ds = profile.get_device().first_depth_sensor()
        depth_scale = ds.get_depth_scale()  # units -> meters
        vsp = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        intr = vsp.get_intrinsics()
        fx, fy = float(intr.fx), float(intr.fy)
        cx, cy = int(intr.ppx), int(intr.ppy)

        # warmup: let the sensor reach thermal/exposure steady state
        for _ in range(args.warmup):
            pipe.wait_for_frames()

        r = args.patch
        stack = []
        for _ in range(args.frames):
            fr = pipe.wait_for_frames().get_depth_frame()
            if not fr:
                continue
            d = np.asanyarray(fr.get_data()).astype(np.float32) * depth_scale
            stack.append(d[cy - r:cy + r, cx - r:cx + r])
        stack = np.stack(stack, 0)  # (N, 2r, 2r) meters
    finally:
        pipe.stop()

    valid = stack > 0
    frac_valid = valid.mean(0)                       # per-pixel valid fraction
    good = frac_valid > 0.8                          # keep stable pixels only
    if good.sum() < 20:
        sys.exit("too few stable pixels in the patch; move closer, ensure the "
                 "target fills the center, or raise --patch")
    sd = np.where(valid, stack, np.nan)
    per_pixel_std = np.nanstd(sd, axis=0)            # temporal std per pixel (m)
    per_pixel_mean = np.nanmean(sd, axis=0)
    sigma_z = float(np.nanmedian(per_pixel_std[good]))
    z = float(np.nanmedian(per_pixel_mean[good]))

    s = _load_samples()
    s["samples"] = [x for x in s["samples"] if x.get("tag") != args.tag]
    s["samples"].append({"tag": args.tag, "z_m": round(z, 4),
                         "sigma_z_m": round(sigma_z, 6),
                         "fx": fx, "fy": fy, "W": W, "H": H,
                         "n_frames": int(stack.shape[0]),
                         "valid_frac": round(float(good.mean()), 3)})
    json.dump(s, open(SAMP, "w"), indent=1)
    print(f"[{args.tag}] range z = {z*100:.1f} cm | temporal sigma_z = "
          f"{sigma_z*1e3:.2f} mm | fx = {fx:.1f} | {W}x{H} | "
          f"valid {good.mean()*100:.0f}%")
    print(f"saved to {SAMP}  ({len(s['samples'])} ranges so far)")
    if z < 0.20:
        print("WARNING: below the D435i MinZ at this resolution; move back.")


def fit(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from d435i_noise import D435iParams, fit_sigma_d, params_to_json, sigma_z
    s = _load_samples()["samples"]
    if len(s) < 2:
        sys.exit("need at least 2 ranges; run 'measure' at 3-4 distances first")
    fxs = {round(x["fx"]) for x in s}
    whs = {(x["W"], x["H"]) for x in s}
    if len(whs) > 1:
        sys.exit(f"samples mix resolutions {whs}; recapture at one resolution")
    fx = float(np.median([x["fx"] for x in s]))
    fy = float(np.median([x["fy"] for x in s]))
    W, H = s[0]["W"], s[0]["H"]
    zs = np.array([x["z_m"] for x in s])
    stds = np.array([x["sigma_z_m"] for x in s])
    p = D435iParams(fx=fx, fy=fy, baseline_m=BASELINE_M)
    sd, per = fit_sigma_d(zs, stds, p)
    p.sigma_d_px = sd
    # MinZ scales with resolution; the 848x480 default is 0.195 m
    if (W, H) != (848, 480):
        print(f"NOTE: min_z default {p.min_z} m is for 848x480; adjust for "
              f"{W}x{H} if you changed resolution.")
    d = params_to_json(p)
    json.dump(d, open(args.out, "w"), indent=1)
    print("per-range sigma_d estimates (px):",
          [round(float(x), 3) for x in per])
    print(f"fitted sigma_d = {sd:.3f} px  (typical D435i 0.05-0.20)")
    print("residual check (mm), measured vs model:")
    for x in s:
        pred = float(sigma_z(x["z_m"], p)) * 1e3
        print(f"  {x['tag']}: z={x['z_m']*100:4.1f}cm  meas="
              f"{x['sigma_z_m']*1e3:5.2f}  model={pred:5.2f}")
    print(f"wrote {args.out}  (fx={fx:.1f}, {W}x{H}, baseline={BASELINE_M} m)")
    if sd < 0.03 or sd > 0.4:
        print("WARNING: sigma_d outside the usual range; check target flatness, "
              "tilt, filtering, or that ranges span your working distance.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="capture one range")
    m.add_argument("--tag", required=True, help="label, e.g. r030 for 0.30 m")
    m.add_argument("--width", type=int, default=848)
    m.add_argument("--height", type=int, default=480)
    m.add_argument("--frames", type=int, default=60)
    m.add_argument("--warmup", type=int, default=60)
    m.add_argument("--patch", type=int, default=20,
                   help="half-size of the central patch in px")
    m.set_defaults(func=measure)
    f = sub.add_parser("fit", help="fit sigma_d and write noise.json")
    f.add_argument("--out", default="noise.json")
    f.set_defaults(func=fit)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
