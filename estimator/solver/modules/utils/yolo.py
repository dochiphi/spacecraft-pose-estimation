import numpy as np
import json
import os
from ultralytics import YOLO


class YOLODetect:
    def __init__(self, model_path, keypoints3d_path=None):
        self.model = YOLO(model_path)
        # face outward normals (object frame), built from keypoints3d.json so
        # the geometric-consistency filter can reject impossible face pairs.
        self.face_normals = {}
        if keypoints3d_path is None:
            keypoints3d_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "keypoints3d.json")
        try:
            kp = json.load(open(keypoints3d_path))
            groups = {}
            for name, xyz in kp.items():
                # name like "kpt_a_top_left" -> face key "a"
                face = name.split("_")[1]
                groups.setdefault(face, []).append(xyz)
            center = np.mean(list(kp.values()), axis=0)
            for face, pts in groups.items():
                n = np.mean(pts, axis=0) - center
                self.face_normals[face] = n / np.linalg.norm(n)
        except Exception:
            self.face_normals = {}   # filter no-ops if normals unavailable

    def get_class_names(self):
        return self.model.names

    def get_model(self):
        return self.model

    def _face_key(self, class_id):
        """Map a YOLO class id to the face key used in face_normals (a/b/c/d)."""
        name = str(self.model.names[int(class_id)]).lower()
        # handles 'facea'/'face_a'/'a' -> 'a'
        return name[-1]

    def run_inference(self, image, conf=0.6):
        result = self.model(image, conf=conf)[0]
        keypoints = result.keypoints.xy.cpu().numpy()
        bboxes = result.boxes.xyxy.cpu().numpy()
        classes_predicted = result.boxes.cls.cpu().numpy().astype(int)
        boxes_conf = result.boxes.conf.cpu().numpy()
        kps_conf = result.keypoints.conf.cpu().numpy()

        if len(classes_predicted):
            # 1) keep only the highest-confidence detection per class
            best = {}
            for i, c in enumerate(classes_predicted):
                c = int(c)
                if c not in best or boxes_conf[i] > boxes_conf[best[c]]:
                    best[c] = i
            keep = sorted(best.values())
            classes_predicted = classes_predicted[keep]
            keypoints = keypoints[keep]
            kps_conf = kps_conf[keep]
            bboxes = bboxes[keep]
            boxes_conf = boxes_conf[keep]

            # 2) reject geometrically impossible face pairs. On a convex object
            # two opposite faces cannot both be visible; if an opposite pair
            # (normal dot < -0.5) is detected, the lower-confidence one is a
            # misclassification, so drop it.
            if len(classes_predicted) > 1 and self.face_normals:
                keep = list(range(len(classes_predicted)))
                changed = True
                while changed and len(keep) > 1:
                    changed = False
                    for ii in range(len(keep)):
                        for jj in range(ii + 1, len(keep)):
                            i, j = keep[ii], keep[jj]
                            fi = self._face_key(classes_predicted[i])
                            fj = self._face_key(classes_predicted[j])
                            ni = self.face_normals.get(fi)
                            nj = self.face_normals.get(fj)
                            if ni is not None and nj is not None and \
                                    np.dot(ni, nj) < -0.5:
                                drop = i if boxes_conf[i] < boxes_conf[j] else j
                                keep.remove(drop)
                                changed = True
                                break
                        if changed:
                            break
                idx = np.array(sorted(keep))
                classes_predicted = classes_predicted[idx]
                keypoints = keypoints[idx]
                kps_conf = kps_conf[idx]
                bboxes = bboxes[idx]
                boxes_conf = boxes_conf[idx]

        return classes_predicted, keypoints, kps_conf, bboxes, boxes_conf
