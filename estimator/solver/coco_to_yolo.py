# coco_to_yolo.py — convert the COCO annotations to YOLO pose labels.
import json, os

BASE = "/home/ethan_vision/Vision_with_depth/Robot-Vision/data generator/utils/test_export_05_60_3000"
COCO = f"{BASE}/images/_annotations.coco.json"
OUT  = f"{BASE}/labels"
os.makedirs(OUT, exist_ok=True)

d = json.load(open(COCO))
img = {i["id"]: i for i in d["images"]}

# COCO category_id -> YOLO class. Faces are COCO ids 1..4 -> YOLO 0..3.
# id 0 ("SpaceCrafts") is a supercategory, not a face; skip any annotation using it.
def yolo_class(cat_id):
    return cat_id - 1 if cat_id >= 1 else None

# group annotations by image
by_img = {}
skipped_super = 0
for a in d["annotations"]:
    cls = yolo_class(a["category_id"])
    if cls is None or cls < 0 or cls > 3:
        skipped_super += 1
        continue
    by_img.setdefault(a["image_id"], []).append((cls, a))

written = 0
for img_id, im in img.items():
    W, H = im["width"], im["height"]
    name = os.path.splitext(im["file_name"])[0]
    lines = []
    for cls, a in by_img.get(img_id, []):
        x, y, bw, bh = a["bbox"]                    # COCO bbox = x,y,w,h (top-left)
        xc = (x + bw / 2) / W
        yc = (y + bh / 2) / H
        nw = bw / W
        nh = bh / H
        kp = a["keypoints"]                          # flat [x,y,v]*6
        parts = [f"{cls} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"]
        for i in range(0, len(kp), 3):
            kx = kp[i] / W
            ky = kp[i + 1] / H
            v  = int(kp[i + 2])
            parts.append(f"{kx:.6f} {ky:.6f} {v}")
        lines.append(" ".join(parts))
    # write a label file even if empty? No — YOLO wants a file only if objects exist,
    # but an image with no label file is treated as background. Our frames all have a
    # face, so write only non-empty; log any empties.
    if lines:
        open(f"{OUT}/{name}.txt", "w").write("\n".join(lines) + "\n")
        written += 1

print(f"wrote {written} label files to {OUT}")
print(f"skipped {skipped_super} supercategory/again-invalid annotations")
