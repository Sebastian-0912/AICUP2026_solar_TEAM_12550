"""H0 + H1: hotspot recall ceiling and IR module-crop dataset.

For every IR module box we store the raw gray crop AND the median of its neighbours' crops (same image), both
SxS uint8, portrait. Normalisation / augmentation happen later in analysis/hs_cls.py (so gain, gamma and the
ironbow round-trip are applied to crop and neighbours with the same lookup table).
Splits:
  gt    : train GT polygons (label hotspot / solar_panel, group, cause pattern A/B/C/D)
  det   : train detector boxes (bundled best.pt, conf 0.25 + baseline post-processing) -> for official F1_TIoU on
          held-out groups; label = best-IoU GT (>= 0.5) else 'none'
  test  : v04 IR boxes (outputs/v4/detections.json), tagged gray / colour
Outputs: outputs/crops/IR/{gt,det,test}.npz (crop, nb, meta json)
Usage (repo root, env AICUP): python analysis/hs_crops.py [--size 96]
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baseline/reason"))
import failure_analysis as fa  # noqa: E402
from common import approx_group  # noqa: E402

ROOT = fa.ROOT
OUT = os.path.join(ROOT, "outputs/crops/IR")
PATTERN = {"旁路二極體或電池串": "A", "模組板破裂": "B", "隱裂或電性異常": "C", "電池片裂紋": "D"}


def crop(gray, box, S):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    c = gray[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
    if c.size == 0 or min(c.shape) < 3:
        return None
    if c.shape[1] > c.shape[0]:
        c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA)


def build(items, S, rng):
    """items: list of (gray, [(box, meta), ...]) per image -> arrays."""
    crops, nbs, metas = [], [], []
    for gray, objs in items:
        cs = [crop(gray, b, S) for b, _ in objs]
        ok = [i for i, c in enumerate(cs) if c is not None]
        for i in ok:
            others = [cs[j] for j in ok if j != i]
            if len(others) > 30:
                others = [others[j] for j in rng.choice(len(others), 30, replace=False)]
            nb = np.median(np.stack(others), 0).astype(np.uint8) if others else cs[i]
            crops.append(cs[i])
            nbs.append(nb)
            metas.append(dict(objs[i][1], n_nb=len(others), box=[float(v) for v in objs[i][0]]))
    return np.stack(crops), np.stack(nbs), metas


def save(name, arrs):
    c, n, m = arrs
    np.savez(os.path.join(OUT, name + ".npz"), crop=c, nb=n, meta=json.dumps(m, ensure_ascii=False))
    print(f"{name}: {len(m)} crops")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=96)
    S = ap.parse_args().size
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data/supplement/train_groups.csv")))}
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
    raw = {k: v for k, v in fa.load_pred_raw(os.path.join(ROOT, "outputs/analysis/detect"), os.path.join(ROOT, "data/train")).items() if k.startswith("IR/")}
    det = fa.apply(raw, {"solar_panel": .25, "hotspot": .25, "crack": .25})
    reasons = {}
    for f in glob.glob(os.path.join(ROOT, "data/train/IR/label/*.json")):
        stem = os.path.basename(f)[:-5]
        reasons[stem] = [s.get("reason") for s in json.load(open(f, encoding="utf-8"))["shapes"]]

    # H0: recall ceiling on train (optimistic: detector saw these images)
    n = hit = hit_hs = 0
    gt_items, det_items = [], []
    for k in sorted(gt):
        stem = k.split("/")[1]
        gray = cv2.imread(os.path.join(ROOT, "data/train/IR/image", stem + ".jpg"), cv2.IMREAD_GRAYSCALE)
        gpolys = [(o["label"], fa.to_poly(o["points"])) for o in gt[k]]
        dboxes = [o["box"] for o in det.get(k, [])]
        for lab, g in gpolys:
            if lab != "hotspot" or g is None:
                continue
            n += 1
            ious = [fa.box_iou(tuple(g.bounds), b) for b in dboxes]
            hit += max(ious, default=0) >= 0.5
        hit_hs += 0
        objs = []
        for i, o in enumerate(gt[k]):
            p = np.array(o["points"], float)
            pat = PATTERN.get(approx_group("hotspot", reasons[stem][i]).split("/")[-1], "") if o["label"] == "hotspot" else ""
            objs.append(((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()),
                         {"stem": stem, "group": groups[stem], "label": o["label"], "pattern": pat}))
        gt_items.append((gray, objs))
        dobj = []
        gb = [(o["label"], fa.to_poly(o["points"])) for o in gt[k]]
        for o in det.get(k, []):
            best, bl = 0, "none"
            for lab, g in gb:
                if g is None:
                    continue
                v = fa.box_iou(tuple(g.bounds), o["box"])
                if v > best:
                    best, bl = v, lab
            dobj.append((o["box"], {"stem": stem, "group": groups[stem], "label": bl if best >= 0.5 else "none",
                                    "yolo": o["label"], "conf": o["conf"]}))
        det_items.append((gray, dobj))
    print(f"H0 recall ceiling (train, optimistic): {hit}/{n} GT hotspots have a detector box (any class) with IoU>=0.5 = {hit / n:.1%}")
    save("gt", build(gt_items, S, rng))
    save("det", build(det_items, S, rng))

    # test: v04 IR boxes
    v4 = json.load(open(os.path.join(ROOT, "outputs/v4/detections.json")))
    items = []
    for k, v in sorted(v4.items()):
        if "/IR/" not in k:
            continue
        fn = os.path.basename(k)
        rgb = cv2.imread(os.path.join(ROOT, "data", k)).astype(np.int16)
        colour = bool((np.abs(rgb[..., 0] - rgb[..., 1]).mean() + np.abs(rgb[..., 1] - rgb[..., 2]).mean()) / 2 > 2)
        gray = cv2.imread(os.path.join(ROOT, "baseline/outputs/test_IR_gray", fn), cv2.IMREAD_GRAYSCALE)
        objs = []
        for i, o in enumerate(v["objects"]):
            (x0, y0), _, (x1, y1), _ = o["points"]
            objs.append(((x0, y0, x1, y1), {"key": k, "idx": i, "label": o["label"], "colour": colour}))
        items.append((gray, objs))
    save("test", build(items, S, rng))
    t = json.load(open(os.path.join(ROOT, "outputs/v4/detections.json")))
    sz = [np.sqrt((o["points"][2][0] - o["points"][0][0]) * (o["points"][2][1] - o["points"][0][1]))
          for k, v in t.items() if "/IR/" in k for o in v["objects"]]
    gsz = [np.sqrt((b[2] - b[0]) * (b[3] - b[1])) for _, objs in gt_items for b, _ in objs]
    print(f"IR module size (sqrt area px): train GT median {np.median(gsz):.0f} (p10 {np.percentile(gsz, 10):.0f}), "
          f"test median {np.median(sz):.0f} (p10 {np.percentile(sz, 10):.0f})")


if __name__ == "__main__":
    main()
