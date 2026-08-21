import cv2
import numpy as np
from ultralytics import YOLO
import os
import numpy as np
from modules.utils import yolo
from modules.visualize import bbox_kpts_viz
import argparse

parser = argparse.ArgumentParser(description="Run Pose Estimation")
parser.add_argument('-m', '--modelformat', type=str, default='format_3.4', help='Path to the folder containing model weights')
parser.add_argument('-t', '--testdir', type=str, default="/home/ethan_vision/Vision_with_depth/Robot-Vision/data generator/utils/test_export_05_60_3000")
parser.add_argument('-i', '--image', type=str, default='000666.png', help='Path to the input image')


args = parser.parse_args()
model_version = args.modelformat

image_filename = args.image
test_dataset_dir = args.testdir
img_path = os.path.join(test_dataset_dir, f'images/{image_filename}')
model_path = f"/home/ethan_vision/Vision_with_depth/Robot-Vision/estimator/weights/{model_version}/best.pt"
#model_path="/home/ethan_vision/Vision_with_depth/Robot-Vision/TRAIN/training/runs/pose/runs_spacecraft/full100/weights/best.pt"

frame = cv2.imread(img_path)
yoloinstance = yolo.YOLODetect(model_path)
classes_name = yoloinstance.get_class_names()


classes, kpts, kptsconf, bboxes, bboxesconf = yoloinstance.run_inference(frame)

print("classes", classes)
print("keypoints", kpts)
print("keypoints confidence", kptsconf)
print("bboxes confidence", bboxesconf)
print("bboxes", bboxes)
frame, all_colors = bbox_kpts_viz.draw_bbox_keypoints(frame, bboxes, kpts, classes, classes_name, show_image=False, wait=False)
bbox_kpts_viz.draw_confidence_scores(frame, bboxesconf, kptsconf, classes, classes_name, colors=all_colors)
