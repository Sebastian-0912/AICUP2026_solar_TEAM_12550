"""C2: EO module-crop dataset for crack classification.

Each module -> axis-aligned bbox crop (same procedure for train GT and test v1 boxes, so no train/test
processing difference), rotated to portrait, resized to SxS. Pixels outside the visible mask stay black.
Outputs:
  outputs/crops/EO/<split>/<stem>_<idx>.png
  outputs/crops/EO/index.csv  (split, stem, group, idx, label, x0,y0,x1,y1, scale_px, n_modules, conf, path)
Usage (repo root, env AICUP): python analysis/crack_crops.py [--size 160]
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def crop(img, box, size):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(x0, 0), max(y0, 0)
    c = img[y0:y1, x0:x1]
    if c.size == 0:
        return None
    if c.shape[1] > c.shape[0]:  # landscape -> portrait so cell grids align
        c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=160)
    args = ap.parse_args()
    out = os.path.join(ROOT, "outputs/crops/EO")
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data/supplement/train_groups.csv")))}
    rows = []
    # train: GT polygons
    os.makedirs(os.path.join(out, "train"), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(ROOT, "data/train/EO/label/*.json"))):
        stem = os.path.basename(f)[:-5]
        shapes = json.load(open(f, encoding="utf-8"))["shapes"]
        img = cv2.imread(os.path.join(ROOT, "data/train/EO/image", stem + ".jpg"))
        for i, s in enumerate(shapes):
            p = np.array(s["points"], float)
            box = (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
            c = crop(img, box, args.size)
            if c is None:
                continue
            path = f"train/{stem}_{i:03d}.png"
            cv2.imwrite(os.path.join(out, path), c)
            rows.append(dict(split="train", stem=stem, group=groups[stem], idx=i, label=s["label"],
                             x0=box[0], y0=box[1], x1=box[2], y1=box[3],
                             scale_px=np.sqrt((box[2] - box[0]) * (box[3] - box[1])), n_modules=len(shapes), conf="", path=path))
    # test: v1 detections (panel + crack boxes)
    os.makedirs(os.path.join(out, "test"), exist_ok=True)
    det = json.load(open(os.path.join(ROOT, "baseline/outputs/detections.json")))
    for k, v in sorted(det.items()):
        if "/EO/" not in k:
            continue
        stem = os.path.basename(k)[:-4]
        img = cv2.imread(os.path.join(ROOT, "data", k))
        objs = v["objects"]
        for i, o in enumerate(objs):
            (x0, y0), _, (x1, y1), _ = o["points"]
            c = crop(img, (x0, y0, x1, y1), args.size)
            if c is None:
                continue
            path = f"test/{stem}_{i:03d}.png"
            cv2.imwrite(os.path.join(out, path), c)
            rows.append(dict(split="test", stem=stem, group="test", idx=i, label="v1_" + o["label"],
                             x0=x0, y0=y0, x1=x1, y1=y1, scale_px=np.sqrt((x1 - x0) * (y1 - y0)),
                             n_modules=len(objs), conf=o.get("conf", ""), path=path))
    with open(os.path.join(out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    import collections
    c = collections.Counter((r["split"], r["label"]) for r in rows)
    for k in sorted(c):
        print(k, c[k])
    for sp in ("train", "test"):
        s = [r["scale_px"] for r in rows if r["split"] == sp]
        print(f"{sp}: module size (sqrt area px) median {np.median(s):.0f}, p10 {np.percentile(s, 10):.0f}, p90 {np.percentile(s, 90):.0f}")
    s = [r["scale_px"] for r in rows if r["label"] == "crack"]
    print(f"train crack modules: size median {np.median(s):.0f}, p10 {np.percentile(s, 10):.0f}")


if __name__ == "__main__":
    main()
