"""metrics.py - publication-grade pose metrics and uncertainty.

Provides: geodesic rotation error, translation error (absolute and normalized),
SPEED/SPEC-style score (E_R rad + E_t / ||t_gt||), ADD and ADD-S (mandatory for
symmetric objects; plain ADD misrepresents them), ADD-S accuracy at a threshold
and PoseCNN-style AUC, percentile-bootstrap CIs, and a paired bootstrap test
for A/B comparisons (e.g. gated vs ungated) on the same frame set.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# np.trapezoid is NumPy >= 2.0; np.trapz on older releases (both integrate)
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


# ----------------------------- per-frame errors ----------------------------- #
def rotation_error_deg(R_gt, R_est) -> float:
    c = (np.trace(np.asarray(R_gt).T @ np.asarray(R_est)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def translation_error_m(t_gt, t_est) -> float:
    return float(np.linalg.norm(np.asarray(t_gt) - np.asarray(t_est)))


def translation_error_norm(t_gt, t_est) -> float:
    n = np.linalg.norm(t_gt)
    return translation_error_m(t_gt, t_est) / max(n, 1e-9)


def speed_score(T_gt, T_est) -> float:
    """SPEC2019/SPEED convention: rotation error in radians + normalized
    translation error, summed."""
    er = np.radians(rotation_error_deg(T_gt[:3, :3], T_est[:3, :3]))
    et = translation_error_norm(T_gt[:3, 3], T_est[:3, 3])
    return float(er + et)


def add_metric(model_pts, T_gt, T_est) -> float:
    P = np.asarray(model_pts)
    a = (T_gt[:3, :3] @ P.T).T + T_gt[:3, 3]
    b = (T_est[:3, :3] @ P.T).T + T_est[:3, 3]
    return float(np.linalg.norm(a - b, axis=1).mean())


def adds_metric(model_pts, T_gt, T_est) -> float:
    """Symmetric ADD: mean nearest-neighbor distance from the estimated model
    placement into the ground-truth placement."""
    P = np.asarray(model_pts)
    a = (T_gt[:3, :3] @ P.T).T + T_gt[:3, 3]
    b = (T_est[:3, :3] @ P.T).T + T_est[:3, 3]
    d, _ = cKDTree(a).query(b, workers=-1)
    return float(d.mean())


# ------------------------------- aggregates -------------------------------- #
def accuracy_at(values, thresh) -> float:
    v = np.asarray(values, float)
    return float((v < thresh).mean()) if v.size else float("nan")


def auc_of_metric(values, max_thresh, n=200) -> float:
    """PoseCNN-style area under accuracy(threshold) for threshold in
    [0, max_thresh], normalized to [0, 1]."""
    v = np.asarray(values, float)
    if v.size == 0:
        return float("nan")
    th = np.linspace(0.0, max_thresh, n)
    acc = np.array([(v < t).mean() for t in th])
    return float(_trapz(acc, th) / max_thresh)


def bootstrap_ci(values, n_boot=10000, ci=95, stat=np.mean, seed=0):
    """Percentile bootstrap CI of a statistic. Returns (stat, lo, hi)."""
    v = np.asarray(values, float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, (n_boot, v.size))
    s = stat(v[idx], axis=1)
    a = (100 - ci) / 2
    return float(stat(v)), float(np.percentile(s, a)), \
        float(np.percentile(s, 100 - a))


def paired_bootstrap(a, b, n_boot=10000, ci=95, seed=0):
    """Paired A/B on the same frames. Returns dict with mean difference (a-b),
    CI, and a two-sided bootstrap p-value for mean(a-b) != 0.
    Negative mean_diff with a below the CI of zero means A improves on B when
    lower is better (errors)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape and a.size > 1, "paired arrays required"
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, (n_boot, d.size))
    m = d[idx].mean(1)
    al = (100 - ci) / 2
    lo, hi = np.percentile(m, [al, 100 - al])
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    p = min(1.0, max(p, 1.0 / n_boot))
    return {"mean_diff": float(d.mean()), "ci_lo": float(lo),
            "ci_hi": float(hi), "p_value": float(p), "n": int(d.size)}


def summarize(name, rot_deg, t_norm, adds=None, diam=None,
              n_boot=5000, seed=0) -> dict:
    rot = np.asarray(rot_deg, float)
    tn = np.asarray(t_norm, float)
    m, lo, hi = bootstrap_ci(rot, n_boot=n_boot, seed=seed)
    out = {"name": name, "n": int(rot.size),
           "rot_mean_deg": m, "rot_ci95": [lo, hi],
           "rot_median_deg": float(np.median(rot)),
           "rot_p90_deg": float(np.percentile(rot, 90)),
           "rot_max_deg": float(rot.max()) if rot.size else float("nan"),
           "frames_gt_10deg": int((rot > 10).sum()),
           "tnorm_mean": float(tn.mean()) if tn.size else float("nan"),
           "speed_mean": float((np.radians(rot) + tn).mean())
           if rot.size else float("nan")}
    if adds is not None and diam:
        out["adds_mean_m"] = float(np.mean(adds))
        out["adds_acc_0p1d"] = accuracy_at(adds, 0.1 * diam)
        out["adds_auc_0p1d"] = auc_of_metric(adds, 0.1 * diam)
    return out
