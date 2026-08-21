"""temporal_check.py - ground-truth-free alias-jump detection on pose streams.

Physics: between consecutive frames a tumbling body cannot rotate by ~an alias
angle while its translation stays continuous. A frame whose rotation delta
matches a known alias angle (within tolerance) with a small translation delta
is flagged as a flip, not motion. Standalone now; Build 4 absorbs this into
the multi-hypothesis filter (a plain EKF locks onto the wrong basin, so this
check, or full multi-hypothesis logic, is required there).

Actions on flip: 'hold_last' (default, output last accepted pose) or
'passthrough' (flag only).
"""
from __future__ import annotations

import numpy as np


def _rot_angle_deg(R1, R2):
    c = (np.trace(np.asarray(R1).T @ np.asarray(R2)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


class AliasJumpDetector:
    def __init__(self, alias_angles_deg, rot_tol_deg: float = 10.0,
                 trans_frac: float = 0.05, trans_abs_m: float = 0.03,
                 max_rate_deg_s: float | None = None,
                 action: str = "hold_last"):
        """alias_angles_deg: from symmetry_scan (e.g. [90, 180, 270]).
        rot_tol_deg: half-width of the window around each alias angle.
        trans_frac / trans_abs_m: translation delta counted as 'continuous'
        if below max(trans_abs_m, trans_frac * range).
        max_rate_deg_s: optionally also flag any physically impossible rate."""
        self.alias = sorted(float(a) for a in alias_angles_deg)
        self.tol = rot_tol_deg
        self.tf = trans_frac
        self.ta = trans_abs_m
        self.max_rate = max_rate_deg_s
        self.action = action
        self._last_T = None
        self._last_t = None

    def is_alias_angle(self, ang_deg: float) -> bool:
        return any(abs(ang_deg - a) < self.tol for a in self.alias)

    def reset(self):
        self._last_T = None
        self._last_t = None

    def update(self, T: np.ndarray, t_s: float) -> dict:
        """Feed pose T (4x4, cam_T_obj) at time t_s (seconds).
        Returns {'flip_suspect', 'rate_violation', 'action', 'T_out',
                 'd_rot_deg', 'd_trans_m'}."""
        out = {"flip_suspect": False, "rate_violation": False,
               "action": "accept", "T_out": T, "d_rot_deg": 0.0,
               "d_trans_m": 0.0}
        if self._last_T is None:
            self._last_T, self._last_t = T.copy(), t_s
            return out
        dr = _rot_angle_deg(self._last_T[:3, :3], T[:3, :3])
        dt = float(np.linalg.norm(T[:3, 3] - self._last_T[:3, 3]))
        out["d_rot_deg"], out["d_trans_m"] = dr, dt
        rng = float(np.linalg.norm(self._last_T[:3, 3]))
        trans_cont = dt < max(self.ta, self.tf * rng)
        if self.is_alias_angle(dr) and trans_cont:
            out["flip_suspect"] = True
        dt_s = max(t_s - self._last_t, 1e-6)
        if self.max_rate is not None and dr / dt_s > self.max_rate:
            out["rate_violation"] = True
        if (out["flip_suspect"] or out["rate_violation"]) \
                and self.action == "hold_last":
            out["action"] = "hold_last"
            out["T_out"] = self._last_T.copy()
        else:
            self._last_T, self._last_t = T.copy(), t_s
        return out


if __name__ == "__main__":
    from scipy.spatial.transform import Rotation as Rsp
    rng = np.random.default_rng(0)
    det = AliasJumpDetector([90, 180, 270], rot_tol_deg=10)
    T = np.eye(4)
    T[:3, 3] = [0, 0, 0.5]
    flips = 0
    for k in range(30):
        dR = Rsp.from_rotvec(np.radians(2.0) * np.array([0, 0, 1])).as_matrix()
        T = T.copy()
        T[:3, :3] = T[:3, :3] @ dR
        if k == 15:  # inject a flip
            F = Rsp.from_rotvec(np.radians(180) * np.array([0, 0, 1])).as_matrix()
            Tf = T.copy()
            Tf[:3, :3] = Tf[:3, :3] @ F
            r = det.update(Tf, k * 0.1)
        else:
            r = det.update(T, k * 0.1)
        flips += r["flip_suspect"]
    print("flips flagged:", flips, "(expect 1)")
    assert flips == 1
    print("temporal_check self-test PASS")
