"""Crack bench, score 2: frozen DINOv3 features of the EO module crops, for several views of every crop (as plan/16 did for IR).

Views of a crop (160 x 160 colour, portrait; analysis/crack_crops.py):
  n0                    the stored crop
  fh, fv, r180          flips / 180 degree rotation
  tx-, tx+, ty-, ty+    the box moved by max(1 pixel, 2% of the side) in the image, crop made again
  s+, s-                the box grown / shrunk by the same amount, crop made again
Sets:
  train_native   n0 only                      (must reproduce outputs/dino/EO_train.npz)
  train_ts       all views at TEST SCALE: after the view, the crop is shrunk to the row's size in outputs/crack_bench/ts_px.npy and
                 enlarged again (analysis/ck_resnet.py)
  test           all views                    (n0 must reproduce outputs/dino/EO_test.npz)
Features = [CLS, mean patch token] of the frozen ViT-L/16, exactly as analysis/dino_feats.py.
Outputs: outputs/crack_bench/feat/<set>/<view>.npy (float16, N x 2048), check.json
Usage (repo root, env AICUP): python analysis/ck_feats.py --set train_native | train_ts | test
"""
import argparse, json, os, sys, time
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crack_cls as C
from ck_resnet import OUT, rows_of, ts_px

ROOT = C.ROOT
FLIP = {"fh": lambda a: a[:, ::-1], "fv": lambda a: a[::-1], "r180": lambda a: a[::-1, ::-1]}
GEO = ["tx-", "tx+", "ty-", "ty+", "s+", "s-"]
VIEWS = ["n0", "fh", "fv", "r180"] + GEO


def geo_box(r, v):
    x0, y0, x1, y1 = [int(round(float(r[k]))) for k in ("x0", "y0", "x1", "y1")]
    x0, y0 = max(x0, 0), max(y0, 0)
    dx, dy = max(1, int(round(0.02 * (x1 - x0)))), max(1, int(round(0.02 * (y1 - y0))))
    return {"n0": (x0, y0, x1, y1), "tx-": (x0 - dx, y0, x1 - dx, y1), "tx+": (x0 + dx, y0, x1 + dx, y1), "ty-": (x0, y0 - dy, x1, y1 - dy), "ty+": (x0, y0 + dy, x1, y1 + dy),
            "s+": (x0 - dx, y0 - dy, x1 + dx, y1 + dy), "s-": (x0 + dx, y0 + dy, x1 - dx, y1 - dy)}[v]


def image_path(r):
    return os.path.join(ROOT, "data", "train/EO/image" if r["split"] == "train" else "test/EO/image", r["stem"] + ".jpg")


def recrop(rows, stored, v):
    """crops of view v made again from the images (BGR, as the stored PNGs); rows that cannot be cut keep the stored crop"""
    out = stored.copy()
    by, fall = {}, 0
    for i, r in enumerate(rows):
        by.setdefault(image_path(r), []).append(i)
    for p, ids in by.items():
        img = cv2.imread(p)
        for i in ids:
            x0, y0, x1, y1 = geo_box(rows[i], "n0")
            c0 = img[y0:y1, x0:x1]
            rot = c0.shape[1] > c0.shape[0]                                             # same rotation to portrait as the stored crop
            a0, b0, a1, b1 = geo_box(rows[i], v)
            c = img[max(b0, 0):max(b1, 1), max(a0, 0):max(a1, 1)]
            if c.size == 0 or min(c.shape[:2]) < 3:
                fall += 1
                continue
            if rot:
                c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
            out[i] = cv2.resize(c, (160, 160), interpolation=cv2.INTER_AREA)
    return out, fall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    a = ap.parse_args()
    from dino_feats import Extractor
    split = "test" if a.set == "test" else "train"
    rows = rows_of(split)
    d = os.path.join(OUT, "feat", a.set)
    os.makedirs(d, exist_ok=True)
    views = ["n0"] if a.set == "train_native" else VIEWS
    todo = [v for v in views if not os.path.exists(os.path.join(d, v + ".npy"))]
    print(a.set, len(rows), "crops; views to do:", todo, flush=True)
    if not todo:
        return
    stored = np.stack([cv2.imread(os.path.join(C.CROPS, r["path"])) for r in rows])          # BGR
    px = ts_px() if a.set == "train_ts" else None
    ex = Extractor()
    chk_path = os.path.join(d, "check.json")
    chk = json.load(open(chk_path)) if os.path.exists(chk_path) else {}
    if any(v in GEO for v in todo):
        c0, f0 = recrop(rows, stored, "n0")
        chk["recrop_n0_identical"] = int((c0.reshape(len(rows), -1) == stored.reshape(len(rows), -1)).all(1).sum())
        chk["rows"] = len(rows)
        print("re-made crops identical to the stored crops:", chk["recrop_n0_identical"], "of", len(rows), flush=True)
        del c0

    def get_fn(arr, v):
        def get(i):
            img = arr[i]
            if v in FLIP:
                img = FLIP[v](img)
            img = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB)
            if px is not None and px[i] < 160:
                img = C.rescale(img, int(px[i]))
            return img
        return get
    for v in todo:
        t = time.time()
        arr, fall = (recrop(rows, stored, v) if v in GEO else (stored, 0))
        f = ex(get_fn(arr, v), len(rows))
        np.save(os.path.join(d, v + ".npy"), f)
        chk.setdefault("seconds", {})[v] = round(time.time() - t, 1)
        chk.setdefault("fallback", {})[v] = fall
        if v == "n0" and a.set != "train_ts":
            ref = np.load(os.path.join(ROOT, "outputs/dino", "EO_train.npz" if split == "train" else "EO_test.npz"))["feat"].astype(np.float32)
            chk["n0_max_abs_diff_to_stored_features"] = float(np.abs(f.astype(np.float32) - ref).max())
            print("n0 against the stored features: largest difference", chk["n0_max_abs_diff_to_stored_features"], flush=True)
        json.dump(chk, open(chk_path, "w"), indent=1)
        print(f"{a.set} {v}: {chk['seconds'][v]} s, fallbacks {fall}", flush=True)
        if v in GEO:
            del arr
    print("FEATS_DONE", a.set, flush=True)


if __name__ == "__main__":
    main()
