"""plan/16: views of every IR panel crop for test-time augmentation of the frozen DINOv3 branch, and their DINOv3 features.

The DINOv3 branch (analysis/dino_feats.py, dino_cls.py config 'f'): 96x96 gray crop -> RGB -> 224x224 (linear) -> ImageNet
normalisation -> frozen ViT-L/16 in bfloat16 -> [CLS, mean patch token] (2,048 numbers) -> standardise -> linear layer.
No weight is changed here; a view is the same panel shown slightly differently.
Views (fixed before any result; amplitudes from plan/16, not tuned):
  t0                        the stored crop
  fh, fv, r180              horizontal flip, vertical flip, 180 degree rotation
  b-5, b+5, b-10, b+10      gray value shift
  c0.9, c1.1                contrast around the median of the valid pixels: m + a (x - m)
  g0.9, g1.1                gamma on [0, 1]
  tx-, tx+, ty-, ty+        the box moved by d = max(1 pixel, 2% of the box side) in the image, crop made again
  s+, s-                    the box grown / shrunk by d on every side, crop made again
Brightness, contrast and gamma change only the valid pixels (gray value > 8) and keep them valid (>= 9); the background stays.
Re-made crops use the same rotation to portrait as the stored crop. A box that becomes smaller than 3 pixels keeps the stored crop.
Outputs: outputs/plan16/feat/<set>/<view>.npy (float16, N x 2048; set = gt | test | det), outputs/plan16/feat/<set>/check.json
Usage (repo root, env AICUP): python analysis/tta_views.py --set gt [--views t0 fh ...]
"""
import argparse, json, os, sys, time
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/plan16")
FLIP = ["fh", "fv", "r180"]
PHOTO = ["b-5", "b+5", "b-10", "b+10", "c0.9", "c1.1", "g0.9", "g1.1"]
GEO = ["tx-", "tx+", "ty-", "ty+", "s+", "s-"]
VIEWS = ["t0"] + FLIP + PHOTO + GEO


def photo(c, v):
    """one photometric view of a uint8 crop; the background (<= 8) is untouched"""
    valid = c > 8
    if not valid.any():
        return c
    x = c.astype(np.float32)
    if v[0] == "b":
        y = x + float(v[1:])
    elif v[0] == "c":
        m = np.median(x[valid])
        y = m + float(v[1:]) * (x - m)
    else:
        y = 255.0 * (x / 255.0) ** float(v[1:])
    out = c.copy()
    out[valid] = np.clip(np.rint(y[valid]), 9, 255).astype(np.uint8)
    return out


def flip(c, v):
    return np.ascontiguousarray({"fh": c[:, ::-1], "fv": c[::-1], "r180": c[::-1, ::-1]}[v])


def geo_box(b, v):
    x0, y0, x1, y1 = [int(round(t)) for t in b]
    dx, dy = max(1, int(round(0.02 * (x1 - x0)))), max(1, int(round(0.02 * (y1 - y0))))
    return {"t0": (x0, y0, x1, y1), "tx-": (x0 - dx, y0, x1 - dx, y1), "tx+": (x0 + dx, y0, x1 + dx, y1), "ty-": (x0, y0 - dy, x1, y1 - dy), "ty+": (x0, y0 + dy, x1, y1 + dy),
            "s+": (x0 - dx, y0 - dy, x1 + dx, y1 + dy), "s-": (x0 + dx, y0 + dy, x1 - dx, y1 - dy)}[v]


def recrop(gray, b, rot, S=96):
    x0, y0, x1, y1 = b
    c = gray[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
    if c.size == 0 or min(c.shape) < 3:
        return None
    if rot:
        c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA)


def load_set(name):
    z = np.load(os.path.join(ROOT, "outputs/crops/IR", name + ".npz"))
    return z["crop"], json.loads(str(z["meta"]))


def image_path(m):
    """the gray image the stored crop was cut from (analysis/hs_crops.py): test crops come from the baseline's gray versions of the
    test images (false-colour images converted there), train crops from the train image read as gray"""
    if "key" in m:
        return os.path.join(ROOT, "baseline/outputs/test_IR_gray", os.path.basename(m["key"]))
    return os.path.join(ROOT, "data/train/IR/image", m["stem"] + ".jpg")


def geo_crops(crops, meta, views):
    """-> {view: (N, 96, 96) uint8}, number of rows that fell back to the stored crop per view"""
    out = {v: crops.copy() for v in views}
    fall = {v: 0 for v in views}
    by = {}
    for i, m in enumerate(meta):
        by.setdefault(image_path(m), []).append(i)
    for p, ids in by.items():
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        for i in ids:
            x0, y0, x1, y1 = geo_box(meta[i]["box"], "t0")
            c0 = gray[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
            rot = c0.shape[1] > c0.shape[0]
            for v in views:
                c = recrop(gray, geo_box(meta[i]["box"], v), rot)
                if c is None:
                    fall[v] += 1
                else:
                    out[v][i] = c
    return out, fall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="gt")
    ap.add_argument("--views", nargs="*", default=VIEWS)
    a = ap.parse_args()
    from dino_feats import Extractor
    d = os.path.join(OUT, "feat", a.set)
    os.makedirs(d, exist_ok=True)
    crops, meta = load_set(a.set)
    todo = [v for v in a.views if not os.path.exists(os.path.join(d, v + ".npy"))]
    print(a.set, len(crops), "crops; views to do:", todo, flush=True)
    if not todo:
        return
    ex = Extractor()
    rgb = lambda c: cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
    chk_path = os.path.join(d, "check.json")
    chk = json.load(open(chk_path)) if os.path.exists(chk_path) else {}
    geo = [v for v in todo if v in GEO]
    G = {}
    if geo:
        t = time.time()
        G, fall = geo_crops(crops, meta, ["t0"] + geo)
        same = int((G["t0"].reshape(len(crops), -1) == crops.reshape(len(crops), -1)).all(1).sum())
        chk.update(recrop_t0_identical=same, rows=len(crops), fallback=fall, recrop_seconds=round(time.time() - t, 1))
        print("re-made crops: t0 identical to the stored crop for", same, "of", len(crops), "rows; fallbacks", fall, flush=True)
        assert same == len(crops), "re-made crops do not reproduce the stored crops: wrong source image"
    for v in todo:
        t = time.time()
        if v == "t0":
            get = lambda i: rgb(crops[i])
        elif v in FLIP:
            get = lambda i, v=v: rgb(flip(crops[i], v))
        elif v in PHOTO:
            get = lambda i, v=v: rgb(photo(crops[i], v))
        else:
            get = lambda i, v=v: rgb(G[v][i])
        f = ex(get, len(crops))
        np.save(os.path.join(d, v + ".npy"), f)
        chk.setdefault("seconds", {})[v] = round(time.time() - t, 1)
        if v == "t0":
            ref = np.load(os.path.join(ROOT, "outputs/dino", f"IR_{a.set}.npz"))["feat"].astype(np.float32)
            dd = np.abs(f.astype(np.float32) - ref)
            chk.update(t0_feat_max_abs_diff=float(dd.max()), t0_feat_mean_abs_diff=float(dd.mean()), t0_rows_identical=int((dd.max(1) == 0).sum()))
            print("t0 features against the stored features: max abs difference", chk["t0_feat_max_abs_diff"], "mean", chk["t0_feat_mean_abs_diff"], flush=True)
        json.dump(chk, open(chk_path, "w"), indent=1)
        print(f"{a.set} {v}: {chk['seconds'][v]} s", flush=True)
    print("VIEWS_DONE", a.set, flush=True)


if __name__ == "__main__":
    main()
