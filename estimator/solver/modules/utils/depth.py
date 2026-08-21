import os
import numpy as np
import open3d as o3d
import OpenEXR
from .constants import Constants

o3d.utility.random.seed(42)   # at module load, or before each sample
# ----------------------------------------------------------------------
# Load a Blender 5.0 Multi-Layer EXR depth pass as a metric depth map (m)
# ----------------------------------------------------------------------
def load_depth_exr(filepath, channel="Depth.V"):
    """
    Read a Blender 5.0 Multi-Layer EXR depth pass into an HxW float32 array
    (meters, in Blender scene units). Blender's Depth pass is the distance
    along the camera optical axis -> matches the pinhole z used by
    bbox_to_cloud.

    The depth lives in a single named float channel (default 'Depth.V').
    Background pixels are a huge sentinel value (~1e10) and are set to 0
    so bbox_to_cloud's z_max rejects them.
    """
    f = OpenEXR.InputFile(filepath)
    dw = f.header()['dataWindow']
    w = dw.max.x - dw.min.x + 1
    h = dw.max.y - dw.min.y + 1
    raw = f.channel(channel)                      # 32-bit FLOAT channel
    z = np.frombuffer(raw, dtype=np.float32).reshape(h, w).copy()
    z[z > 1e6] = 0.0                              # Blender background sentinel -> invalid
    return z


# ----------------------------------------------------------------------
# Primitives: pixel + depth  ->  3D camera-frame geometry
# ----------------------------------------------------------------------
def backproject(u, v, z, cam_mat):
    """
    Back-project a single pixel (u, v) with depth z (meters) to a 3D point
    in the OpenCV camera frame.
    """
    fx, fy = cam_mat[0, 0], cam_mat[1, 1]
    cx, cy = cam_mat[0, 2], cam_mat[1, 2]
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=np.float64)


def bbox_to_cloud(depth, bbox, cam_mat=Constants.cam_mat, depth_scale=1.0,
                  mask=None, z_min=0.1, z_max=10.0, isolate_object=False,
                  cluster_eps=0.01, cluster_min_pts=50):
    """
    Build an observed point cloud (camera frame, meters) from a depth map
    restricted to a bounding box, optionally refined by a mask.

    depth       : HxW depth image (raw sensor units OR meters)
    bbox        : [x1, y1, x2, y2] in pixels
    depth_scale : multiply raw depth by this to get meters
                  (D435i ~ 0.001 ; pass 1.0 if depth is already in meters)
    mask        : optional HxW boolean / 0-1 mask (YOLO box, SAM2, etc.)
    z_min, z_max: reject out-of-range / hole pixels (D435i drops specular
                  and edge pixels -> z == 0)
    isolate_object : if True, DBSCAN-cluster the cloud and keep only the
                  largest cluster -> drops background pixels that fall inside
                  the bbox but are not on the object. Recommended when no mask.
    cluster_eps    : DBSCAN neighbour radius in meters (~1 cm for close range).
    cluster_min_pts: DBSCAN minimum points per cluster.

    Returns Kx3 float64 array. Empty (0,3) array if no valid pixels.
    """
    x1, y1, x2, y2 = [int(round(c)) for c in bbox]
    h, w = depth.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 3), dtype=np.float64)

    us, vs = np.meshgrid(np.arange(x1, x2), np.arange(y1, y2))
    zs = depth[y1:y2, x1:x2].astype(np.float64) * depth_scale

    valid = (zs > z_min) & (zs < z_max) & np.isfinite(zs)
    if mask is not None:
        valid &= mask[y1:y2, x1:x2].astype(bool)

    us, vs, zs = us[valid], vs[valid], zs[valid]
    if us.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    fx, fy = cam_mat[0, 0], cam_mat[1, 1]
    cx, cy = cam_mat[0, 2], cam_mat[1, 2]
    xs = (us - cx) * zs / fx
    ys = (vs - cy) * zs / fy
    cloud = np.stack([xs, ys, zs], axis=1)

    if isolate_object and cloud.shape[0] >= cluster_min_pts:
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud))
        pc_ds = pc.voxel_down_sample(cluster_eps)
        if len(pc_ds.points) >= cluster_min_pts:
            labels = np.asarray(pc_ds.cluster_dbscan(
                eps=cluster_eps, min_points=cluster_min_pts))
            if labels.max() >= 0:
                keep_lbl = np.argmax(np.bincount(labels[labels >= 0]))
                ds_keep = np.asarray(pc_ds.points)[labels == keep_lbl]
                from scipy.spatial import cKDTree
                dists, _ = cKDTree(ds_keep).query(cloud, workers=-1)
                cloud = cloud[dists < cluster_eps * 1.5]

    return cloud


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _pose_to_matrix(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def _mesh_to_source(vertices, faces, n_sample):
    """CAD mesh (object frame) -> sampled surface point cloud with normals."""
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32)))
    mesh.compute_vertex_normals()
    return mesh.sample_points_uniformly(number_of_points=n_sample)


def _visible_source(vertices, faces, R_init, t_init, n_sample):
    """
    Sample the mesh, place it at the init pose (camera frame), and keep only
    the points visible from the camera (hidden-point removal). This makes the
    ICP source a single-view partial surface that matches the depth cloud,
    instead of a full closed mesh whose back-side points have no correspondence.
    Returned in the OBJECT frame, with normals, ready as the ICP source.
    """
    src = _mesh_to_source(vertices, faces, n_sample)
    Tinit = _pose_to_matrix(R_init, t_init)
    src.transform(Tinit)                                # object -> camera frame

    pts = np.asarray(src.points)
    diameter = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    camera = [0.0, 0.0, 0.0]                            # camera at origin (camera frame)
    radius = diameter * 100.0                           # Open3D HPR radius heuristic
    try:
        _, idx = src.hidden_point_removal(camera, radius)
        vis = src.select_by_index(idx)
    except Exception:
        vis = src                                       # fallback: keep full sample
    if len(vis.points) < 50:
        vis = src
    vis.transform(np.linalg.inv(Tinit))                 # back to object frame for ICP init
    vis.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
    return vis


# ----------------------------------------------------------------------
# Path B: dense point-to-plane ICP refinement
# ----------------------------------------------------------------------
def icp_refine(R_init, t_init, vertices, faces, observed_cloud,
               max_corr_dist=0.02, max_iter=50, n_sample=5000,
               min_points=50, mesh_offset=None):
    """
    Refine an initial PnP pose with coarse-to-fine point-to-plane ICP.

    R_init, t_init : initial pose (object -> camera), OpenCV frame.
                     UNITS of t_init MUST match observed_cloud units (meters).
    vertices, faces: CAD model (object frame, SAME units as t_init).
    observed_cloud : Kx3 sensor/Cycles points (camera frame, meters).
    mesh_offset    : optional (3,) translation (meters) subtracted from the
                     mesh vertices to bring the mesh origin into the SAME frame
                     as the keypoints PnP used. Use when spacecraft.obj and
                     coords.json have different origins. Pass the measured
                     (mesh_centroid - keypoint_centroid).

    A multi-stage schedule (loose -> tight correspondence distance) lets ICP
    absorb a moderate mesh/keypoint origin offset before refining, instead of
    rejecting almost all correspondences at a tight radius from the start.

    Returns (R, t (3x1), fitness, inlier_rmse) at the FINEST stage.
    Falls back to the input pose when the cloud is too sparse.
    """
    t_init = np.asarray(t_init, dtype=np.float64).reshape(3, 1)
    if observed_cloud.shape[0] < min_points:
        return np.asarray(R_init, dtype=np.float64), t_init, 0.0, np.inf

    # bring the mesh origin into the keypoint frame PnP used, if they differ
    if mesh_offset is not None:
        vertices = np.asarray(vertices, dtype=np.float64) - np.asarray(mesh_offset, dtype=np.float64).reshape(3)

    # source = only the mesh surface visible from the camera at the init pose,
    # so a single-view depth cloud has real correspondences (avoids back-side pull)
    source = _visible_source(vertices, faces, R_init, t_init, n_sample)

    target = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.asarray(observed_cloud, dtype=np.float64)))
    target.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=max_corr_dist * 4.0, max_nn=30))

    # coarse -> fine correspondence radii (meters). Coarse stage swallows the
    # offset; fine stages refine to the final fit. Tied to max_corr_dist so the
    # finest stage equals the caller's requested precision.
    schedule = [max_corr_dist * 5.0, max_corr_dist * 2.5, max_corr_dist]

    T = _pose_to_matrix(R_init, t_init)
    result = None
    p2l = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    for dist in schedule:
        result = o3d.pipelines.registration.registration_icp(
            source, target, dist, T, p2l,
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=max_iter))
        T = result.transformation

    return (T[:3, :3].copy(),
            T[:3, 3].reshape(3, 1).copy(),
            result.fitness,
            result.inlier_rmse)


def rotation_angle_between(R_a, R_b):
    """Geodesic angle (degrees) between two rotation matrices."""
    R_d = np.asarray(R_b) @ np.asarray(R_a).T
    c = (np.trace(R_d) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def gated_icp_refine(R_pnp, t_pnp, vertices, faces, observed_cloud,
                     fitness_min=0.30, min_rot_change_deg=5.0,
                     max_rot_change_deg=30.0, mesh_offset=None,
                     keep_pnp_translation=True, **icp_kwargs):
    """
    DEPLOYABLE gate: refine with ICP, then accept the result ONLY if it is
    trustworthy WITHOUT ground truth. Uses GT-free signals only:

      1. fitness >= fitness_min                    (ICP actually registered)
      2. min_rot_change_deg <= pose rotation moved < max_rot_change_deg

    Lower bound: if ICP barely moves the pose, PnP was already good and the
    refinement only adds noise (and hurts translation) -> skip it.
    Upper bound: a large jump on a symmetric target is a symmetry alias
    (~90/180 deg), not a fix -> reject it.

    keep_pnp_translation: a single-view depth cloud under-constrains the
    camera axis, so ICP improves ROTATION but degrades TRANSLATION. With this
    True (default), an accepted pose takes rotation from ICP and translation
    from PnP -- the strong axis of each estimator.

    Returns (R, t, used_icp, fitness, rot_change_deg):
      used_icp True  -> ICP rotation accepted (translation per flag)
      used_icp False -> fell back to the PnP pose
    """
    R_pnp = np.asarray(R_pnp, dtype=np.float64)
    t_pnp = np.asarray(t_pnp, dtype=np.float64).reshape(3, 1)

    R_icp, t_icp, fit, rmse = icp_refine(
        R_pnp, t_pnp, vertices, faces, observed_cloud,
        mesh_offset=mesh_offset, **icp_kwargs)

    rot_change = rotation_angle_between(R_pnp, R_icp)
    accept = (fit >= fitness_min) and \
             (min_rot_change_deg <= rot_change < max_rot_change_deg)

    if accept:
        t_out = t_pnp if keep_pnp_translation else t_icp
        return R_icp, t_out, True, fit, rot_change
    return R_pnp, t_pnp, False, fit, rot_change


# ----------------------------------------------------------------------
# Validation: depth consistency against the transformed mesh
# ----------------------------------------------------------------------
def depth_consistency(R, t, vertices, faces, observed_cloud,
                      max_dist=0.05, n_sample=5000):
    """
    Independent validation metric (NOT used inside ICP scoring).

    Places the CAD surface at pose (R, t), then measures how well the
    observed cloud sits on it:
        mean_residual : mean nearest-surface distance of inliers (meters)
        inlier_ratio  : fraction of observed points within max_dist

    Lower residual + higher inlier_ratio = better pose.
    """
    if observed_cloud.shape[0] == 0:
        return np.inf, 0.0

    source = _mesh_to_source(vertices, faces, n_sample)
    source.transform(_pose_to_matrix(R, t))          # object -> camera frame

    target = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.asarray(observed_cloud, dtype=np.float64)))

    # distance from each observed point to nearest CAD-surface point
    dists = np.asarray(target.compute_point_cloud_distance(source))
    inliers = dists[dists < max_dist]
    inlier_ratio = inliers.size / dists.size
    mean_residual = float(inliers.mean()) if inliers.size else np.inf
    return mean_residual, inlier_ratio
