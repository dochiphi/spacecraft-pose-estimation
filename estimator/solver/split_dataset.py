# split_dataset.py — 80/10/10 split into Ultralytics pose layout.
import os, glob, random, shutil

BASE = "/home/ethan_vision/Vision_with_depth/Robot-Vision/data generator/utils/test_export_05_60_3000"
OUT  = "/home/ethan_vision/Vision_with_depth/Robot-Vision/TRAIN/dataset_3000"  # new training dataset root
SEED = 42
RATIOS = (0.8, 0.1, 0.1)   # train, val, test

random.seed(SEED)

img_dir = f"{BASE}/images"
lbl_dir = f"{BASE}/labels"

# only frames that have BOTH an image and a label
names = []
for img in glob.glob(f"{img_dir}/*.png"):
    n = os.path.splitext(os.path.basename(img))[0]
    if os.path.exists(f"{lbl_dir}/{n}.txt"):
        names.append(n)
names.sort()
random.shuffle(names)

n = len(names)
n_tr = int(n * RATIOS[0])
n_va = int(n * RATIOS[1])
splits = {
    "train": names[:n_tr],
    "val":   names[n_tr:n_tr + n_va],
    "test":  names[n_tr + n_va:],
}

for sub in splits:
    os.makedirs(f"{OUT}/images/{sub}", exist_ok=True)
    os.makedirs(f"{OUT}/labels/{sub}", exist_ok=True)

for sub, ns in splits.items():
    for name in ns:
        shutil.copy(f"{img_dir}/{name}.png", f"{OUT}/images/{sub}/{name}.png")
        shutil.copy(f"{lbl_dir}/{name}.txt", f"{OUT}/labels/{sub}/{name}.txt")

print(f"total labeled frames: {n}")
for sub, ns in splits.items():
    print(f"  {sub}: {len(ns)}")
print(f"dataset root: {OUT}")

# write the test frame list so your evaluation can use exactly the held-out frames
import json
json.dump(splits["test"], open(f"{OUT}/test_frames.json", "w"))
print(f"wrote test_frames.json ({len(splits['test'])} frames) — use these for final evaluation")
