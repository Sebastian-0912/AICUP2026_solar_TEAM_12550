"""Can boxes follow tilted modules? Turn each axis-aligned box into a polygon using the visible (non-black) pixels inside it.

The submission format accepts polygons (3+ points), and the labels are tilted quadrilaterals. The detector only gives
upright rectangles. Wherever a module borders the black background, the visible pixels inside the box show its true outline:
  hull   convex hull of the largest visible region inside the box (simplified)
  rrect  rotated rectangle (minimum-area rectangle) around that region
Boxes that are completely visible are left unchanged (no information about the tilt).
Evaluation: official F1_TIoU on TRAIN with the bundled detector's boxes (conf 0.25), rectangle vs hull vs rrect.
Usage (repo root, env AICUP): python analysis/poly_refine.py
Reusable: refine(gray, box, mode, ...) -> list of [x, y] points.

v08 used the defaults (off=0.5, pad=0): about half a pixel too small per side, which hurts tiny modules.
Corrected setting (v10+, train F1_TIoU 0.9275 -> 0.9417): EO off=0.5, IR off=0.0, both ring=1, clip=True.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def refine(gray, box, mode="hull", full=0.985, off=0.5, pad=0, eps=0.01, ring=0, clip=False):
    """off: offset added to pixel indices (0 = a pixel's coordinate is its index, 0.5 = its centre);
    pad: extra pixel rows / columns after the box's right and bottom edge; ring: extra pixels on all four sides;
    clip: cut the polygon to the detector's box, so it can only trim the box where black is visible, never grow;
    eps: simplification, share of the perimeter. Defaults reproduce v08 (off=0.5, pad=0)."""
    x0, y0, x1, y1 = box
    fx0, fy0, fx1, fy1 = int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1))
    xi0, yi0, xi1, yi1 = max(fx0 - ring, 0), max(fy0 - ring, 0), fx1 + pad + ring, fy1 + pad + ring
    rect = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    sub = (gray[yi0:yi1, xi0:xi1] > 8).astype(np.uint8)
    chk = (gray[max(fy0, 0):fy1, max(fx0, 0):fx1] > 8) if ring else sub          # is the box itself completely visible?
    if sub.size == 0 or chk.size == 0 or chk.mean() > full or sub.sum() < 20:
        return rect
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=4)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_AREA] < 0.3 * chk.size:
        return rect
    cnt = max(cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    if mode == "rrect":
        pts = cv2.boxPoints(cv2.minAreaRect(cnt))
    else:
        hull = cv2.convexHull(cnt)
        pts = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(pts) < 3:
        return rect
    pts = [[float(px + xi0 + off), float(py + yi0 + off)] for px, py in pts]
    if clip:
        from shapely.geometry import Polygon, box as sbox
        b = sbox(x0, y0, x1, y1)
        g = Polygon(pts).buffer(0).intersection(b)
        if g.geom_type != "Polygon" or g.area < 0.3 * b.area or g.area > 0.997 * b.area:
            return rect
        pts = [[float(x), float(y)] for x, y in list(g.exterior.coords)[:-1]]
    return pts


VARIANTS = {                                            # name -> refine() arguments
    "rectangle (now)": None,
    "hull off0.5 pad0 (v08)": dict(off=0.5, pad=0),
    "hull off0 pad1": dict(off=0.0, pad=1),
    "hull off0.25 pad1": dict(off=0.25, pad=1),
    "hull off0.5 pad1": dict(off=0.5, pad=1),
    "hull off0 pad1 eps.004": dict(off=0.0, pad=1, eps=0.004),
    "rrect off0 pad1": dict(off=0.0, pad=1, mode="rrect"),
    "hull off0 ring1 clip": dict(off=0.0, ring=1, clip=True),
    "hull off0.5 ring1 clip": dict(off=0.5, ring=1, clip=True),
}


def main():
    import failure_analysis as fa
    from tiou import CLASSES, score
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if not k.endswith("#size")}
    raw = fa.load_pred_raw(os.path.join(ROOT, "outputs/analysis/detect"), os.path.join(ROOT, "data/train"))
    det = fa.apply(raw, {"solar_panel": .25, "hotspot": .25, "crack": .25})
    preds = {n: {} for n in VARIANTS}
    for k, objs in det.items():
        mod, stem = k.split("/")
        gray = cv2.imread(os.path.join(ROOT, "data/train", mod, "image", stem + ".jpg")).max(2)   # same as v8_polygons.py
        for name, kw in VARIANTS.items():
            preds[name][k] = [{"label": o["label"], "points": [[o["box"][0], o["box"][1]], [o["box"][2], o["box"][3]]] if kw is None
                               else refine(gray, o["box"], **kw)} for o in objs]
    print("TRAIN, bundled detector boxes, official F1_TIoU")
    print(f"   {'shape':26}{'F1_TIoU':>9}" + "".join(f"{c:>14}" for c in CLASSES) + "   (EO only / IR only F1_TIoU)")
    for name, p in preds.items():
        r = score(gt, p)
        eo = score(gt, p, sorted(k for k in gt if k.startswith("EO")))["F1_TIoU"]
        ir = score(gt, p, sorted(k for k in gt if k.startswith("IR")))["F1_TIoU"]
        print(f"   {name:26}{r['F1_TIoU']:>9.4f}" + "".join(f"{r['per_class'][c]['F1']:>14.4f}" for c in CLASSES) + f"   ({eo:.4f} / {ir:.4f})", flush=True)


if __name__ == "__main__":
    main()
