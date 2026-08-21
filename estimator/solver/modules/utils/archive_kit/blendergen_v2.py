"""blendergen_v2.py - add-on functions for the existing Blender 5.0 data
generator. NOT a replacement: call these from the existing script (which
already renders RGB + multilayer EXR depth 'Depth.V' + ground truth via the
compositing_node_group / CompositorNodeOutputFile pipeline).

STATUS: UNTESTED in this environment (no bpy here). Review against the live
generator before a large run; API names follow Blender 4.x/5.x node and light
conventions.

Adds, per the publication-gap list:
  - randomize_sun            varied hard lighting per frame
  - set_earth_background     world environment texture, random image + yaw
  - sample_close_range_pose  close-range sampling with a controllable
                             probability of border-clipped partial views
                             (pure numpy, unit-testable without bpy)
  - apply_object_camera_pose place object given cam_T_obj
  - jitter_roughness         MLI/metallic material variation
  - frame_meta               dict to merge into the existing GT writer
"""
from __future__ import annotations

import math
import os
import random
import numpy as np


# ------------------------- pure math (testable) ---------------------------- #
def sample_close_range_pose(rng, K, W, H, obj_radius_m,
                            z_range=(0.15, 0.60), clip_prob=0.4,
                            clip_margin_frac=0.25):
    """Sample cam_T_obj translation for the close-range regime.
    With probability clip_prob the object center is pushed off-axis far enough
    that its projected disk of radius obj_radius_m clips the frame border
    (partial view: the case where PnP translation degrades and the conditional
    translation policy must be exercised). Returns (t_xyz, clipped_flag)."""
    fx, fy, cx, cy = K
    z = rng.uniform(*z_range)
    r_px = fx * obj_radius_m / z
    if rng.random() < clip_prob:
        # place center so the object disk crosses a border
        side = rng.integers(0, 4)
        if side == 0:    # left border
            u = rng.uniform(-0.4 * r_px, 0.4 * r_px)
            v = rng.uniform(0.2 * H, 0.8 * H)
        elif side == 1:  # right border
            u = (W - 1) + rng.uniform(-0.4 * r_px, 0.4 * r_px)
            v = rng.uniform(0.2 * H, 0.8 * H)
        elif side == 2:  # top border
            u = rng.uniform(0.2 * W, 0.8 * W)
            v = rng.uniform(-0.4 * r_px, 0.4 * r_px)
        else:            # bottom border
            u = rng.uniform(0.2 * W, 0.8 * W)
            v = (H - 1) + rng.uniform(-0.4 * r_px, 0.4 * r_px)
        clipped = True
    else:
        u = rng.uniform(cx - 0.25 * W, cx + 0.25 * W)
        v = rng.uniform(cy - 0.25 * H, cy + 0.25 * H)
        clipped = False
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    return np.array([x, y, z]), clipped


def projected_clips_border(t_xyz, K, W, H, obj_radius_m) -> bool:
    fx, fy, cx, cy = K
    z = t_xyz[2]
    u = fx * t_xyz[0] / z + cx
    v = fy * t_xyz[1] / z + cy
    r = fx * obj_radius_m / z
    return (u - r < 0) or (u + r > W - 1) or (v - r < 0) or (v + r > H - 1)


# ------------------------------ bpy helpers -------------------------------- #
def randomize_sun(rng, sun_name="Sun", energy_range=(2.0, 12.0),
                  min_elevation_deg=-20.0):
    """Random sun direction over the sphere (space: no up), random strength.
    Returns metadata dict."""
    import bpy
    sun = bpy.data.objects[sun_name]
    az = rng.uniform(0, 2 * math.pi)
    el = math.asin(rng.uniform(math.sin(math.radians(min_elevation_deg)), 1.0))
    sun.rotation_euler = (math.pi / 2 - el, 0.0, az)
    e = float(rng.uniform(*energy_range))
    sun.data.energy = e
    return {"sun_azimuth_rad": az, "sun_elevation_rad": el, "sun_energy": e}


def set_earth_background(rng, image_dir, strength_range=(0.5, 2.0)):
    """World environment texture: random Earth/starfield image, random yaw.
    Images: equirectangular preferred; plain photos work as a backdrop too."""
    import bpy
    imgs = [f for f in os.listdir(image_dir)
            if f.lower().endswith((".hdr", ".exr", ".png", ".jpg", ".jpeg"))]
    if not imgs:
        return {"background": None}
    pick = imgs[int(rng.integers(0, len(imgs)))]
    world = bpy.context.scene.world
    world.use_nodes = True
    nt = world.node_tree
    env = nt.nodes.get("BGV2_Env")
    if env is None:
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.name = "BGV2_Env"
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.name = "BGV2_Map"
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        bg.name = "BGV2_BG"
    env.image = bpy.data.images.load(os.path.join(image_dir, pick),
                                     check_existing=True)
    yaw = float(rng.uniform(0, 2 * math.pi))
    nt.nodes["BGV2_Map"].inputs["Rotation"].default_value[2] = yaw
    for n in nt.nodes:
        if n.type == "BACKGROUND":
            n.inputs["Strength"].default_value = float(
                rng.uniform(*strength_range))
    return {"background": pick, "background_yaw_rad": yaw}


def apply_object_camera_pose(obj_name, cam_name, T_co):
    """Place the object so that cam_T_obj equals T_co (camera unchanged).
    Blender camera looks down -Z with +Y up; CV camera looks down +Z with
    +Y down, so apply the fixed flip F = diag(1, -1, -1) between them."""
    import bpy
    from mathutils import Matrix
    F = np.diag([1.0, -1.0, -1.0])
    cam = bpy.data.objects[cam_name]
    obj = bpy.data.objects[obj_name]
    M_cam = np.array(cam.matrix_world)
    T = np.eye(4)
    T[:3, :3] = M_cam[:3, :3] @ F @ np.asarray(T_co)[:3, :3]
    T[:3, 3] = (M_cam[:3, :3] @ F @ np.asarray(T_co)[:3, 3]) + M_cam[:3, 3]
    obj.matrix_world = Matrix(T.tolist())


def jitter_roughness(rng, material_names, delta=0.15):
    import bpy
    out = {}
    for mn in material_names:
        mat = bpy.data.materials.get(mn)
        if not mat or not mat.use_nodes:
            continue
        for n in mat.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                r0 = n.inputs["Roughness"].default_value
                r = float(np.clip(r0 + rng.uniform(-delta, delta), 0.02, 1.0))
                n.inputs["Roughness"].default_value = r
                out[mn] = r
    return out


def frame_meta(frame_id, T_co, clipped, extra=None):
    d = {"id": int(frame_id), "T_gt": np.asarray(T_co).tolist(),
         "clipped": bool(clipped)}
    if extra:
        d.update(extra)
    return d
