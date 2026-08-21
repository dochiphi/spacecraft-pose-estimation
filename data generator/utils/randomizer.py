import sys

import bpy
from mathutils import Vector, Euler, Quaternion, Matrix
from bpy import context
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
import random
import math
from typing import Tuple

from .config import Config

class Bounds():
    def __init__(self, x:Tuple[float, float]=None, y:Tuple[float, float]=None, z:Tuple[float, float]=None):
        self.X = x
        self.Y = y
        self.Z = z


    def setDefault(self):
        self.X = Config.default_position_bounds['x']
        self.Y = Config.default_position_bounds['y']
        self.Z = Config.default_position_bounds['z']
        return self


class RandomizerSettings():
    def __init__(self):
        self.objectBounds:Bounds = None
        self.cameraBounds:Bounds = None
        self.changeObjectPositionX:bool = True
        self.changeObjectPositionY:bool = True
        self.changeObjectPositionZ:bool = False
        self.changeCameraPositionX:bool = True
        self.changeCameraPositionY:bool = True
        self.changeCameraPositionZ:bool = True
        self.rotateObjectX:bool = False
        self.rotateObjectY:bool = False
        self.rotateObjectZ:bool = True
        self.cameraDistance:Tuple = None


class Randomizer():
    def __init__(self, data, settings = None):
        self.data = data
        if settings==None:
            self.settings = RandomizerSettings()
            self.settings.objectBounds = Bounds().setDefault()
            self.settings.cameraBounds = Bounds().setDefault()
        else:
            self.settings = settings

    def _randomize_camera_rotation(self, max_degrees=6):
        camera = self.data.camera
        max_radians = math.radians(max_degrees)
        max_radiansz = math.radians(3)

        #camera.rotation_euler[0] += random.uniform(-max_radians, max_radians)  # X (pitch)
        camera.rotation_euler[1] += random.uniform(-max_radians, max_radians)  # Y (roll)
        camera.rotation_euler[2] += random.uniform(-max_radians, max_radians) 

    def _set_min_max_distance(self):
        distance = (self.data.camera.location - self.data.obj_controller.location).length
        if self.settings.cameraDistance is not None:
            setDistance = random.uniform(*self.settings.cameraDistance)     
            if Config.Verbose:
                print(f"Setting the distance between camera and object: {setDistance} metres")   
            d = (self.data.camera.location - self.data.obj_controller.location).normalized()
            self.data.camera.location = self.data.obj_controller.location + (d * setDistance)
        return distance
    
    def _offset_camera_position(self, offsetVal=0.2):
        offset = offsetVal   
        ox = random.uniform(-offset, offset)
        oy= random.uniform(-offset, offset)        
        offsetVector = Vector((ox, oy, 0))
        self.data.camera.location = self.data.camera.location + offsetVector
        
    def _camera_x_coverage(self, cam, distance):
        # Horizontal FOV in radians
        fov_x = 2 * math.atan(cam.data.sensor_width / (2 * cam.data.lens))
        # Full width at distance
        width = 2 * distance * math.tan(fov_x / 2)
        return width
    
    def _lookAtObject_withoutOffset(self):
        direction = self.data.obj_controller.location - self.data.camera.location
        rot_quat = direction.to_track_quat('-Z', 'Y')
        self.data.camera.rotation_euler = rot_quat.to_euler()
    
    def _lookAtObject(self):
        distance = (self.data.obj_controller.location - self.data.camera.location).length

        width = self._camera_x_coverage(self.data.camera, distance)
        if Config.Verbose:
            print(f"Actual Distance between camera and object: {distance} metres")  
            print(f"Width of the camera coverage at distance {distance} metres is {width} metres")
        dividing_factor = 2
        if distance < 1: dividing_factor = 0.8
        elif distance > 5: dividing_factor = 4
        offset_limit = width // (dividing_factor)
        camera_angle_offset = (-offset_limit, offset_limit)
        offset = random.uniform(*camera_angle_offset)    
        direction = self.data.obj_controller.location - self.data.camera.location
        rot_quat = direction.to_track_quat('-Z', 'Y')
        self.data.camera.rotation_euler = rot_quat.to_euler()
        #offset the angle
        theta_rad = math.atan2(offset, distance)
        local_y_world = self.data.camera.matrix_world.to_3x3() @ Vector((0, 1, 0))
        q = Quaternion(local_y_world, theta_rad)
        self.data.camera.rotation_euler = (q @ self.data.camera.rotation_euler.to_quaternion()).to_euler()
        # print(distance)
        # offset_magnitude = -6
        # local_vector = Vector((offset_magnitude, 0, 0)) # The movement we want in local space
        # world_vector = self.data.camera.matrix_world.to_3x3() @ local_vector
        # offset_location = self.data.camera.location + world_vector

        # direction = self.data.obj_controller.location - offset_location
        # rot_quat = direction.to_track_quat('-Z', 'Y')
        # self.data.camera.rotation_euler = rot_quat.to_euler()

    def randomize_camera_object_position(self):
        #bounds
        objBoundsX = self.settings.objectBounds.X
        objBoundsY = self.settings.objectBounds.Y
        objBoundsZ = self.settings.objectBounds.Z
        camBoundsX = self.settings.cameraBounds.X
        camBoundsY = self.settings.cameraBounds.Y
        camBoundsZ = self.settings.cameraBounds.Z

        rotation = (0, 360)
        reduce = 0.066
        reducedBoundsX = (objBoundsX[0]+reduce, objBoundsX[1] - reduce)
        reducedBoundsY = (objBoundsY[0]+reduce, objBoundsY[1] - reduce)
        #random object orientation and position
        obj = self.data.obj_controller
        camera = self.data.camera
        objx = obj.location.x
        objy = obj.location.y
        objz = obj.location.z
        objRx = 0
        objRy = 0
        objRz = 0
        #change coordinates
        if self.settings.changeObjectPositionX: objx = random.uniform(*reducedBoundsX)
        if self.settings.changeObjectPositionY: objy = random.uniform(*reducedBoundsY)
        if self.settings.changeObjectPositionZ: objz = random.uniform(*objBoundsZ)

        if self.settings.rotateObjectX: objRx = random.uniform(*rotation)
        if self.settings.rotateObjectY: objRy = random.uniform(*rotation)
        if self.settings.rotateObjectZ: objRz = random.uniform(*rotation)
        
        obj.location = Vector((objx, objy, objz))
        # set a provisional random rotation; alias case overrides below
        obj.rotation_euler = (math.radians(objRx),
                              math.radians(objRy),
                              math.radians(objRz))

        # random camera position
        if self.settings.changeCameraPositionX: camx = random.uniform(*camBoundsX)
        if self.settings.changeCameraPositionY: camy = random.uniform(*camBoundsY)
        if self.settings.changeCameraPositionZ: camz = random.uniform(*camBoundsZ)
        if random.random() > 0.05:
            self.data.camera.location = Vector((camx, camy, camz))
        distance = self._set_min_max_distance()      # camera now at final position

        # NOW aim a face, with the camera in its final spot
        if random.random() < Config.alias_prone_fraction:
            self._alias_face = self._orient_face_toward_camera()
        else:
            self._alias_face = None

        self._lookAtObject()

    def randomize_lights(self):
        energyR = (1, 8)
        lightProperty = self.data.lights.objects[0].data
        lightProperty.energy = random.uniform(*energyR)
        for p in self.data.lights.objects:
                p.hide_render = random.random() < 0.15
    def _orient_face_toward_camera(self, tilt_deg=(3, 12)):
        """Rotate the object so one randomly chosen face normal points at the
        camera (alias-prone near-head-on view), with random in-plane spin and a
        few degrees of tilt so PnP flips cleanly rather than degenerating."""
        import mathutils
        # face normals in the OBJECT local frame (from keypoint geometry)
        normals = {
            'a': mathutils.Vector(( 0,  1,  0)),
            'b': mathutils.Vector((-1,  0,  0)),
            'c': mathutils.Vector(( 0, -1,  0)),
            'd': mathutils.Vector(( 1,  0,  0)),
        }
        face = random.choice(list(normals))
        n_local = normals[face]
        cam = self.data.camera.location
        obj = self.data.obj_controller.location
        # direction from object to camera, in world
        to_cam = (cam - obj).normalized()
        # base rotation: map the local face normal onto the object->camera dir
        q_align = n_local.rotation_difference(to_cam)
        # random in-plane spin about the viewing axis
        spin = mathutils.Quaternion(to_cam, random.uniform(0, 2*math.pi))
        # small tilt so the face is NEAR head-on, not perfectly coplanar
        tilt_axis = mathutils.Vector((random.uniform(-1,1),
                                      random.uniform(-1,1),
                                      random.uniform(-1,1))).normalized()
        tilt = mathutils.Quaternion(
            tilt_axis, math.radians(random.uniform(*tilt_deg)))
        q = tilt @ spin @ q_align
        self.data.obj_controller.rotation_euler = q.to_euler()
        return face





