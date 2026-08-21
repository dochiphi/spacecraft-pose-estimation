# constants_synth.py — intrinsics for SYNTHETIC (Blender) eval only.
# Principal point is image-center because Blender renders centered unless shifted.
import numpy as np

class ConstantsSynth:
    fx = 915.5166015625      # keep ONLY if Blender focal length matches D435i (see note)
    fy = 915.607421875
    cx = 640.0               # 1280 / 2
    cy = 360.0               # 720 / 2
    cam_mat = np.array([[fx, 0, cx],
                        [0, fy, cy],
                        [0,  0,  1]], dtype=np.float32)
    dist_coeffs = np.zeros((5, 1), dtype=np.float32)
