"""d435i_noise.py - convert clean metric depth (Blender EXR Z pass) into
RealSense D435i-like depth. Array-in / array-out: float32 meters in, float32
meters out (0 = invalid), plus optional Z16 uint16 millimeters.

Model order (documented, matters):
  1. validity masks from CLEAN geometry: MinZ/MaxZ, stereo occlusion shadow
     (right-imager z-buffer test, also yields the physical left invalid band),
     grazing-incidence / material dropout probability from surface normals
  2. disparity-space corruption: Gaussian matching noise sigma_d, then
     quantization to the ASIC subpixel step (default 1/32 px) -> reproduces the
     quadratic axial error sigma_z = z^2 * sigma_d / (f * B) and the far-range
     depth stepping
  3. edge corruption: lateral jitter resampling in a band around depth
     discontinuities, plus a fraction of fg/bg-mixed flying pixels
  4. apply invalidity + random speckle and blob dropouts
  5. optional uint16 mm conversion (0 = invalid)

Defaults are 848x480 D435i values. sigma_d_px and the dropout parameters must
be FIT TO REAL CAPTURES of the mockup at 3-4 ranges (see fit_sigma_d) before
results are quoted; 0.08 px is a plausible starting point, real units often
land 0.08-0.17 px.

Exact-parity option (not implemented here): push frames through librealsense's
own post-processing filters via the pyrealsense2 software-device API.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage as ndi


@dataclass
class D435iParams:
    fx: float = 447.0           # depth focal px (848x480, HFOV ~87 deg)
    fy: float = 447.0
    baseline_m: float = 0.050
    subpixel_px: float = 1.0 / 32.0
    sigma_d_px: float = 0.08    # FIT TO REAL DATA
    min_z: float = 0.195        # 848x480; ~0.28 at 1280x720
    max_z: float = 10.0
    # edges
    edge_jump_m: float = 0.02
    edge_band_px: int = 2
    edge_sigma_px: float = 0.7
    fly_prob: float = 0.30
    # grazing / material dropout
    grazing_deg: float = 78.0
    grazing_soft: float = 0.10  # ramp width in cos units
    grazing_pmax: float = 0.90
    # speckle
    speckle_prob: float = 0.010
    blob_rate_per_px: float = 3e-5
    blob_iters_max: int = 2
    occlusion: bool = True


def sigma_z(z, p: D435iParams):
    """Theoretical axial std (m) at range z (m)."""
    return np.asarray(z, float) ** 2 * p.sigma_d_px / (p.fx * p.baseline_m)


def fit_sigma_d(z_ranges_m, measured_std_m, p: D435iParams | None = None):
    """Given per-range std of a fronto-parallel flat target from REAL captures,
    return the least-squares sigma_d (px): sigma_d = sigma_z * f * B / z^2."""
    p = p or D435iParams()
    z = np.asarray(z_ranges_m, float)
    s = np.asarray(measured_std_m, float)
    est = s * p.fx * p.baseline_m / z ** 2
    return float(np.median(est)), est


class D435iSim:
    def __init__(self, params: D435iParams | None = None, seed: int = 0,
                 cx: float | None = None, cy: float | None = None):
        self.p = params or D435iParams()
        self.rng = np.random.default_rng(seed)
        self.cx = cx
        self.cy = cy

    # ---------------- internals ---------------- #
    def _normals_cos_incidence(self, z, cx, cy):
        p = self.p
        H, W = z.shape
        u, v = np.meshgrid(np.arange(W, dtype=float),
                           np.arange(H, dtype=float))
        zf = np.where(z > 0, z, np.nan)
        X = (u - cx) / p.fx * zf
        Y = (v - cy) / p.fy * zf
        P = np.stack([X, Y, zf], -1)
        du = np.gradient(P, axis=1)
        dv = np.gradient(P, axis=0)
        n = np.cross(du, dv)
        nn = np.linalg.norm(n, axis=-1, keepdims=True)
        n = n / np.where(nn > 1e-12, nn, 1.0)
        Vd = -P / np.linalg.norm(np.where(np.isfinite(P), P, 1.0),
                                 axis=-1, keepdims=True)
        cosi = np.abs(np.nansum(n * Vd, axis=-1))
        cosi[~np.isfinite(cosi)] = 1.0
        return cosi

    def _occlusion_mask(self, z, valid):
        """Right-imager visibility test. Right camera at +baseline along +x, so
        pixels shift LEFT in the right image; losers of the per-ray z-buffer
        are stereo-shadowed. Also invalidates the physical left band where the
        right ray falls outside the sensor (band width = disparity px)."""
        p = self.p
        H, W = z.shape
        d_px = np.zeros_like(z)
        d_px[valid] = p.fx * p.baseline_m / z[valid]
        u = np.arange(W)[None, :].repeat(H, 0)
        v = np.arange(H)[:, None].repeat(W, 1)
        ur = np.round(u - d_px).astype(int)
        inb = valid & (ur >= 0) & (ur < W)
        zbuf = np.full((H, W), np.inf, np.float32)
        np.minimum.at(zbuf, (v[inb], ur[inb]), z[inb])
        eps = np.maximum(0.003, 3.0 * sigma_z(z, p))
        occ = np.zeros_like(valid)
        occ[inb] = z[inb] > zbuf[v[inb], ur[inb]] + eps[inb]
        occ |= valid & ~inb            # left invalid band
        return occ

    def _edge_masks(self, z, valid):
        p = self.p
        zi = np.where(valid, z, np.inf)
        lo = ndi.minimum_filter(zi, size=3)
        zi2 = np.where(valid, z, -np.inf)
        hi = ndi.maximum_filter(zi2, size=3)
        jump = (hi - lo) > p.edge_jump_m
        jump &= np.isfinite(hi) & np.isfinite(lo)
        band = ndi.binary_dilation(jump, iterations=p.edge_band_px)
        return jump, band & valid

    # ---------------- main ---------------- #
    def __call__(self, z_m: np.ndarray, material_dropout: np.ndarray | None = None,
                 return_uint16: bool = False):
        """z_m: float depth in meters, 0/NaN/inf = no surface.
        material_dropout: optional HxW float [0..1] extra dropout probability
        (e.g. MLI / specular masks exported from Blender).
        Returns float32 meters with 0 = invalid; optionally also uint16 mm."""
        p = self.p
        z = np.asarray(z_m, np.float32).copy()
        z[~np.isfinite(z)] = 0.0
        valid = z > 1e-6
        H, W = z.shape
        cx = self.cx if self.cx is not None else (W - 1) / 2.0
        cy = self.cy if self.cy is not None else (H - 1) / 2.0

        # 1) masks from clean geometry
        inv = ~valid
        inv |= valid & ((z < p.min_z) | (z > p.max_z))
        if p.occlusion:
            inv |= self._occlusion_mask(z, valid)
        cosi = self._normals_cos_incidence(z, cx, cy)
        cthr = np.cos(np.radians(p.grazing_deg))
        pg = np.clip((cthr - cosi) / max(p.grazing_soft, 1e-6) + 1.0, 0, 1)
        pg = pg * p.grazing_pmax
        if material_dropout is not None:
            pg = np.clip(pg + np.asarray(material_dropout, float), 0, 1)
        inv |= valid & (self.rng.random((H, W)) < pg)

        # 2) disparity noise + quantization
        zq = z.copy()
        d = np.zeros_like(z)
        d[valid] = p.fx * p.baseline_m / z[valid]
        d[valid] += self.rng.normal(0.0, p.sigma_d_px, size=int(valid.sum()))
        d = np.round(d / p.subpixel_px) * p.subpixel_px
        good = valid & (d > 1e-3)
        zq[good] = p.fx * p.baseline_m / d[good]
        zq[valid & ~good] = 0.0

        # 3) edge corruption
        _, band = self._edge_masks(z, valid)
        if band.any():
            ii, jj = np.nonzero(band)
            oj = self.rng.normal(0, p.edge_sigma_px, ii.size)
            oi = self.rng.normal(0, p.edge_sigma_px, ii.size)
            js = np.clip(np.round(jj + oj), 0, W - 1).astype(int)
            is_ = np.clip(np.round(ii + oi), 0, H - 1).astype(int)
            zq[ii, jj] = zq[is_, js]
            fly = self.rng.random(ii.size) < p.fly_prob
            if fly.any():
                zi = np.where(valid, z, np.inf)
                zfg = ndi.minimum_filter(zi, size=3)[ii[fly], jj[fly]]
                zi2 = np.where(valid, z, -np.inf)
                zbg = ndi.maximum_filter(zi2, size=3)[ii[fly], jj[fly]]
                a = self.rng.uniform(0.2, 0.8, int(fly.sum()))
                mix = a * zfg + (1 - a) * zbg
                okm = np.isfinite(mix)
                tgt = (ii[fly][okm], jj[fly][okm])
                zq[tgt] = mix[okm]

        # 4) invalidity + speckle
        zq[inv] = 0.0
        sp = self.rng.random((H, W)) < p.speckle_prob
        nblob = self.rng.poisson(p.blob_rate_per_px * H * W)
        if nblob:
            bm = np.zeros((H, W), bool)
            bi = self.rng.integers(0, H, nblob)
            bj = self.rng.integers(0, W, nblob)
            bm[bi, bj] = True
            bm = ndi.binary_dilation(
                bm, iterations=int(self.rng.integers(1, p.blob_iters_max + 1)))
            sp |= bm
        zq[sp] = 0.0
        zq[zq < 0] = 0.0

        if return_uint16:
            u16 = np.clip(np.round(zq * 1000.0), 0, 65535).astype(np.uint16)
            return zq.astype(np.float32), u16
        return zq.astype(np.float32)


def simulate(z_m, params: D435iParams | None = None, seed: int = 0, **kw):
    return D435iSim(params, seed=seed)(z_m, **kw)


def params_to_json(p: D435iParams) -> dict:
    return asdict(p)


def params_from_json(d: dict) -> D435iParams:
    p = D435iParams()
    for k, v in d.items():
        if hasattr(p, k):
            setattr(p, k, v)
    return p
