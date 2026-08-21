# Test file to test few features of the model
# does the following:
# runs inference
# runs pnp algorithm to get the 3d coordinates of the object in camera frame
# draws mesh with the predicted orientation on the image
# calculates rotation and translation error

#update
#works with both single-class and multi-class objects
#single-class object : entire object is considered as one class while calculating the bounding box
#multi-class object : An object is divided into multiple classes depending on its features to calculate the bounding box for each feature

import cv2
import numpy as np
from ultralytics import YOLO
import os
import numpy as np
from modules.utils import *
from modules.utils.threeD_mesh import *
from modules.visualize import pose_viz
import argparse
from modules.utils import depth   

parser = argparse.ArgumentParser(description="Run Pose Estimation")
parser.add_argument('-m', '--modelformat', type=str, default='format_3.4', help='Path to the folder containing model weights')
parser.add_argument('-t', '--testdir', type=str, default='home/sabal/Vision_with_depth/closeup_dataset', help='Path to the test dataset directory')
parser.add_argument('-i', '--image', type=str, default='002711.png', help='Path to the input image')


args = parser.parse_args()
model_version = args.modelformat
coords_version = 'format_3'

image_filename = args.image
test_dataset_dir = args.testdir
img_path = os.path.join(test_dataset_dir, f'images/{image_filename}')
matrix_file = os.path.join(test_dataset_dir, f'transformation_matrices/{os.path.splitext(image_filename)[0]}.txt')


coords_file = f"/home/sabal/Vision_with_depth/Robotic-Vison/estimator/model/coords/{coords_version}/coords.json"
model_path = f"/home/sabal/Vision_with_depth/Robotic-Vision/estimator/weights/{model_version}/best.pt"
mesh_file = "/home/sabal/Vision_with_depth/Robotic-Vison/estimator/model/test.obj"


frame = cv2.imread(img_path)
yoloinstance = yolo.YOLODetect(model_path)
pnpinstance = pnp.PoseSolver()
pnpinstance.initialize(coords_file, yoloinstance.get_class_names())

classes, kpts, kptsconf, bboxes, bboxesconf = yoloinstance.run_inference(frame)

vertices_array = load_obj_vertices(mesh_file)
faces_array = load_obj_faces(mesh_file)

if model_version.startswith('format_2'):
    success, rvec, tvec, object_points, image_points = pnpinstance.format_single_class_keypoints_and_solve_pose(kpts)
else:
    success, rvec, tvec, object_points, image_points = pnpinstance.format_multi_class_keypoints_and_solve_pose(kpts, classes, kpts_conf=kptsconf)

if success:
    Rotation_Matrix, _ = cv2.Rodrigues(rvec)

    # --- Path B: dense ICP refinement (close range only) ---
    if depth_available and close_range:
        observed_cloud = depth.bbox_to_cloud(
            depth_map, bboxes[0], depth_scale=0.001)   # D435i raw -> meters
        Rotation_Matrix, tvec, fitness, rmse = depth.icp_refine(
            Rotation_Matrix, tvec, vertices_array, faces_array, observed_cloud)
        rvec, _ = cv2.Rodrigues(Rotation_Matrix)
        print(f"ICP fitness={fitness:.3f} rmse={rmse*1000:.2f}mm")

        # --- validation (independent depth source) ---
        resid, inlier = depth.depth_consistency(
            Rotation_Matrix, tvec, vertices_array, faces_array, observed_cloud)
        print(f"Depth residual={resid*1000:.2f}mm inliers={inlier:.2%}")

    # existing error analysis now runs on the refined pose
    Rvec_Blender_to_OpenCV, Tvec_Blender_to_OpenCV = load_blender_matrix(matrix_file)
    
else:
    print("failed")
