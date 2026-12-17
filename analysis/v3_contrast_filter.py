"""v3: relabel low-contrast hotspot boxes as solar_panel.

Rule (from analysis/module_features.py): a real hotspot module has a hot spot much brighter than its own body.
For each predicted IR hotspot box, gap = p99 - median of the visible (non-black) gray pixels inside the box.
If gap < THR, the box is relabelled 'solar_panel' (the module is still there, so it keeps earning panel credit),
unless a solar_panel box already covers it (IoU >= 0.5), in which case it is dropped.

Modes:
  train : score v1 vs v3 on train IR with the official F1_TIoU (bundled detector, optimistic), sweep THR,
          and draw images whose hotspot predictions changed.
  test  : apply to baseline detections.json -> outputs/v3/detections.json (then run reason inference).
Usage (repo root, env AICUP):
  python analysis/v3_contrast_filter.py train [--thr 35]
  python analysis/v3_contrast_filter.py test --thr 35
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import failure_analysis as fa  # noqa: E402
from tiou import score  # noqa: E402

ROOT = fa.ROOT


def gap(gray, box):
    x0, y0, x1, y1 = box
    c = gray[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))]
    v = c[c > 8]
    return float(np.percentile(v, 99) - np.median(v)) if len(v) >= 20 else 0.0


def relabel(objs, gray, thr):
    """objs: list of dicts with 'label' and 'box' (x0,y0,x1,y1). Returns new list + list of changed boxes."""
    panels = [o["box"] for o in objs if o["label"] == "solar_panel"]
    out, changed = [], []
    for o in objs:
        if o["label"] == "hotspot":
            g = gap(gray, o["box"])
            o = dict(o, gap=g)
            if g < thr:
                changed.append(o)
                if any(fa.box_iou(o["box"], p) >= 0.5 for p in panels):
                    continue  # already covered by a panel box: drop
                o = dict(o, label="solar_panel")
        out.append(o)
    return out, changed


def to_points(objs):
    return [dict(o, points=[[o["box"][0], o["box"][1]], [o["box"][2], o["box"][3]]]) for o in objs]


def draw_pair(key, gt, v1, v3, changed, path):
    mod, stem = key.split("/")
    base = Image.open(os.path.join(ROOT, "data/train", mod, "image", stem + ".jpg")).convert("RGB")
    tiles = []
    for name, objs in (("v1", v1), ("v3", v3)):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for o in gt.get(key, []):
            if o["label"] == "hotspot":
                d.polygon([tuple(p) for p in o["points"]], outline=(0, 255, 0), width=3)
        for o in objs:
            if o["label"] == "hotspot":
                d.rectangle(o["box"], outline=(255, 0, 0), width=2)
        if name == "v3":
            for o in changed:
                d.rectangle(o["box"], outline=(255, 160, 0), width=2)
                d.text((o["box"][0] + 2, o["box"][1] + 2), f"gap {o['gap']:.0f}", fill=(255, 160, 0))
        d.rectangle([0, 0, 260, 14], fill=(0, 0, 0))
        d.text((3, 1), f"{name} {stem}  green=GT hotspot red=pred hotspot" + (" orange=relabelled" if name == "v3" else ""),
               fill=(255, 255, 0))
        tiles.append(im)
    w, h = base.size
    out = Image.new("RGB", (2 * w, h))
    out.paste(tiles[0], (0, 0))
    out.paste(tiles[1], (w, 0))
    out.save(path, quality=85)


def run_train(thr_list, thr_vis):
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
    raw = {k: v for k, v in fa.load_pred_raw(os.path.join(ROOT, "outputs/analysis/detect"), os.path.join(ROOT, "data/train")).items()
           if k.startswith("IR/")}
    conf = {"solar_panel": .25, "hotspot": .25, "crack": .25}
    v1 = fa.apply(raw, conf)
    grays = {k: cv2.imread(os.path.join(ROOT, "data/train/IR/image", k.split("/")[1] + ".jpg"), cv2.IMREAD_GRAYSCALE) for k in v1}
    keys = sorted(gt)
    r1 = score(gt, to_points_all(v1), keys)["per_class"]
    print("TRAIN IR (bundled detector saw these images -> optimistic). Hotspot/panel TIoU F1 (R / P / #pred):")
    fmt = lambda r: f"{r['F1']:.4f} ({r['R']:.3f}/{r['P']:.3f}/{r['n_pred']})"
    print(f"  v1            hotspot {fmt(r1['hotspot'])}   panel {fmt(r1['solar_panel'])}")
    best = None
    for thr in thr_list:
        v3, ch = {}, {}
        for k, objs in v1.items():
            v3[k], ch[k] = relabel(objs, grays[k], thr)
        r3 = score(gt, to_points_all(v3), keys)["per_class"]
        n = sum(len(c) for c in ch.values())
        print(f"  v3 thr={thr:<3}    hotspot {fmt(r3['hotspot'])}   panel {fmt(r3['solar_panel'])}   relabelled {n}")
        if thr == thr_vis:
            best = (v3, ch)
    # where did relabelled boxes come from? true hotspot vs FP
    v3, ch = best
    tp = fp = 0
    for k, cs in ch.items():
        gpolys = [fa.to_poly(o["points"]) for o in gt.get(k, []) if o["label"] == "hotspot"]
        for o in cs:
            b = fa.to_poly([[o["box"][0], o["box"][1]], [o["box"][2], o["box"][3]]])
            hit = any(g is not None and g.intersects(b) and g.intersection(b).area / (g.area + b.area - g.intersection(b).area) >= 0.5 for g in gpolys)
            tp += hit
            fp += not hit
    print(f"\nthr={thr_vis}: relabelled boxes that were TRUE hotspots (IoU>=0.5 with GT): {tp}, false positives: {fp}")
    vis = os.path.join(ROOT, "outputs/v3/vis_train")
    os.makedirs(vis, exist_ok=True)
    for k in [k for k, c in ch.items() if c][:16]:
        draw_pair(k, gt, v1[k], v3[k], ch[k], os.path.join(vis, k.replace("/", "_") + ".jpg"))
    print(f"drew {min(16, sum(1 for c in ch.values() if c))} changed train images to {vis}")


def to_points_all(d):
    return {k: to_points(v) for k, v in d.items()}


def run_test(thr):
    src = os.path.join(ROOT, "baseline/outputs/detections.json")
    det = json.load(open(src))
    out_dir = os.path.join(ROOT, "outputs/v3")
    os.makedirs(os.path.join(out_dir, "vis_test"), exist_ok=True)
    n_ch, rows = 0, []
    new = {}
    for key, v in det.items():
        if "/IR/" not in key:
            new[key] = v
            continue
        fn = os.path.basename(key)
        gray = cv2.imread(os.path.join(ROOT, "baseline/outputs/test_IR_gray", fn), cv2.IMREAD_GRAYSCALE)
        objs = [dict(o, box=(o["points"][0][0], o["points"][0][1], o["points"][2][0], o["points"][2][1])) for o in v["objects"]]
        res, ch = relabel(objs, gray, thr)
        n_ch += len(ch)
        for o in res:
            o.pop("box", None)
            o.pop("gap", None)
        new[key] = dict(v, objects=res)
        if ch:
            rows.append((key, objs, res, ch))
    json.dump(new, open(os.path.join(out_dir, "detections.json"), "w"), ensure_ascii=False)
    cnt = lambda d, l: sum(o["label"] == l for v in d.values() for o in v["objects"])
    print(f"thr={thr}: relabelled {n_ch} hotspot boxes in {len(rows)} images; hotspots {cnt(det, 'hotspot')} -> {cnt(new, 'hotspot')}, "
          f"panels {cnt(det, 'solar_panel')} -> {cnt(new, 'solar_panel')}")
    # visualise changed test images: left v1, right v3
    for key, before, after, ch in rows[:16]:
        fn = os.path.basename(key)
        base = Image.open(os.path.join(ROOT, "baseline/outputs/test_IR_gray", fn)).convert("RGB")
        tiles = []
        for name, objs in (("v1", before), ("v3", after)):
            im = base.copy()
            d = ImageDraw.Draw(im)
            for o in objs:
                if o["label"] == "hotspot":
                    p = o["points"]
                    d.rectangle([p[0][0], p[0][1], p[2][0], p[2][1]], outline=(255, 0, 0), width=2)
            if name == "v3":
                for o in ch:
                    d.rectangle(o["box"], outline=(255, 160, 0), width=2)
                    d.text((o["box"][0] + 2, o["box"][1] + 2), f"gap {o['gap']:.0f}", fill=(255, 160, 0))
            d.rectangle([0, 0, 200, 14], fill=(0, 0, 0))
            d.text((3, 1), f"{name} {fn}", fill=(255, 255, 0))
            tiles.append(im)
        out = Image.new("RGB", (1280, 512))
        out.paste(tiles[0], (0, 0))
        out.paste(tiles[1], (640, 0))
        out.save(os.path.join(out_dir, "vis_test", fn), quality=85)
    print(f"wrote {out_dir}/detections.json and vis_test/ ({min(16, len(rows))} images)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "test"])
    ap.add_argument("--thr", type=float, default=35)
    a = ap.parse_args()
    if a.mode == "train":
        run_train([20, 25, 30, 35, 40, 45], a.thr)
    else:
        run_test(a.thr)
