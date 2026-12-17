"""Plan 22, step 1: the EO glare map carried into the thermal image, and "cleaned" thermal crops.

Module "remove": where the EO photo of the same moment shows glare, the thermal pixels are set to 0 = "no information" (everywhere in
the hotspot code a pixel of 0 - 8 is outside the module), so every score looks at the module without the reflected area.
  glare map   analysis/eo_glare2.py::masks (threshold capped at near white), 270 x 480
  carried     EO point = a * thermal point + t  (shot alignment: analysis/mv_hotspot.py::align_train for training, the sources of
              analysis/nb_feats.py::box_tf for test; a false-colour shot only if its alignment was fitted, not the default one)
  widened     by WIDEN = 3% of the median module side of the image (alignment error), fixed, not tuned
  removed     a crop pixel is removed if any part of it lies under the widened map; all other pixels of the stored crop stay bit for bit
For the affected rows the same is done for the six shifted / scaled DINOv3 views (analysis/tta_views.py::geo_box, recrop).
Outputs: <dst>  npz: idx (affected rows), gm (their 96 x 96 removal maps, bit-packed), share (per row: removed part of the visible
         pixels), aligned (per row: an EO alignment exists), geo views of the affected rows (v_tx-, ... : cleaned crops), check numbers
Usage (repo root, env AICUP):
  python analysis/rf_mask.py --set train                      -> outputs/reflect/gt_cut.npz
  python analysis/rf_mask.py --set chain --out outputs/nb2    -> outputs/nb2/cut.npz
"""
import argparse, json, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/reflect")
WIDEN, S = 0.03, 96
GEO = ["tx-", "tx+", "ty-", "ty+", "s+", "s-"]


def thermal_mask(eo_mask, tf, shape, widen_px):
    """EO glare map (270 x 480 bool) -> bool mask in thermal pixels"""
    a, tx, ty = tf
    M = np.float32([[a / 4, 0, tx / 4], [0, a / 4, ty / 4]])                              # thermal pixel -> pixel of the quarter-size EO map
    t = cv2.warpAffine(eo_mask.astype(np.uint8), M, (shape[1], shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
    if t.any() and widen_px > 0:
        t = cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * widen_px + 1, 2 * widen_px + 1)))
    return t > 0


def cut_views(gray, tmask, box):
    """-> stored-style crop, removal map (bool) of it, {geo view: cleaned crop}; None if the box gives no crop"""
    import hs_crops as HC
    import tta_views as TV
    c = HC.crop(gray, box, S)
    if c is None:
        return None
    tm = tmask.astype(np.float32)
    g = HC.crop(tm, box, S) > 1e-6
    x0, y0, x1, y1 = TV.geo_box(box, "t0")
    c0 = gray[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
    rot = c0.shape[1] > c0.shape[0]
    views = {}
    for v in GEO:
        b = TV.geo_box(box, v)
        cv_, gv = TV.recrop(gray, b, rot, S), TV.recrop(tm, b, rot, S)
        if cv_ is None:
            cv_, gv = c, g.astype(np.float32)
        cv_ = cv_.copy()
        cv_[gv > 1e-6] = 0
        views[v] = cv_
    return c, g, views


def _image(a):
    cv2.setNumThreads(1)
    import eo_glare2 as G2
    ir_path, eo_path, tf, ids, boxes = a
    m1 = G2.masks(eo_path)[1]
    if not m1.any():
        return []
    gray = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
    side = np.median([max(b[2] - b[0], b[3] - b[1]) for b in boxes])
    tm = thermal_mask(m1, tf, gray.shape, max(1, int(round(WIDEN * side))))
    if not tm.any():
        return []
    out = []
    for i, b in zip(ids, boxes):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        if not tm[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)].any():
            continue
        r = cut_views(gray, tm, b)
        if r is None or not r[1].any():
            continue
        out.append((i, r[0], np.packbits(r[1]), {v: c for v, c in r[2].items()}))
    return out


def jobs_train():
    import mv_hotspot as MVH
    z = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))
    crop, meta = z["crop"], json.loads(str(z["meta"]))
    al = MVH.align_train(sorted({m["stem"] for m in meta}), {m["stem"]: m["group"] for m in meta})
    by = {}
    for i, m in enumerate(meta):
        by.setdefault(m["stem"], []).append(i)
    aligned = np.zeros(len(meta), bool)
    J = []
    for st, ids in by.items():
        ep = os.path.join(ROOT, "data/train/EO/image", st + ".jpg")
        if al[st][0] < 0.85 or not os.path.exists(ep):
            continue
        aligned[ids] = True
        J.append((os.path.join(ROOT, "data/train/IR/image", st + ".jpg"), ep, tuple(float(v) for v in al[st][1:]), ids, [meta[i]["box"] for i in ids]))
    return crop, J, aligned


def shot_tf(rows):
    """scale + shift per test shot; None if not aligned (gray: agreement under 0.85; false colour: only the default alignment exists)"""
    import eo_gate as EG
    modes = np.load(os.path.join(ROOT, "outputs/xmodal/align_modes.npy"), allow_pickle=True)
    fc = {r[0]: (float(r[6]), float(r[7]), float(r[8])) for r in modes if r[5] >= 0.8}
    alg = EG.align_gray(sorted({os.path.basename(r["key"])[:-4] for r in rows if not r["colour"]}))
    out = {}
    for r in rows:
        st = os.path.basename(r["key"])[:-4]
        if st not in out:
            out[st] = fc.get(st) if r["colour"] else (tuple(float(v) for v in alg[st][1:]) if alg[st][0] >= 0.85 else None)
    return out


def jobs_chain(out):
    import nb_feats as NF
    rows, _ = NF.load_rows(out)
    crop = NF.load_set(out)[0]
    tf = shot_tf(rows)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["key"], []).append(i)
    aligned = np.zeros(len(rows), bool)
    J = []
    for k, ids in by.items():
        st = os.path.basename(k)[:-4]
        ep = os.path.join(ROOT, "data/test/EO/image", st + ".jpg")
        if tf[st] is None or not os.path.exists(ep):
            continue
        aligned[ids] = True
        J.append((os.path.join(ROOT, "baseline/outputs/test_IR_gray", os.path.basename(k)), ep, tf[st], ids, [rows[i]["box"] for i in ids]))
    return crop, J, aligned


def load(path):
    """-> {row: 96 x 96 bool removal map}, share per row, aligned per row, {view: {row: cleaned crop}}"""
    z = np.load(path)
    idx = z["idx"]
    gm = np.unpackbits(z["gm"], axis=1)[:, :S * S].reshape(-1, S, S).astype(bool)
    return {int(i): g for i, g in zip(idx, gm)}, z["share"], z["aligned"], {v: {int(i): c for i, c in zip(idx, z["v_" + v])} for v in GEO}


def clean(crop, gm):
    c = crop.copy()
    c[gm] = 0
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["train", "chain"], required=True)
    ap.add_argument("--out", default="outputs/nb2")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.set == "train":
        crop, J, aligned = jobs_train()
        dst = os.path.join(OUT, "gt_cut.npz")
    else:
        crop, J, aligned = jobs_chain(os.path.join(ROOT, a.out))
        dst = os.path.join(ROOT, a.out, "cut.npz")
    with Pool(24) as pool:
        res = [r for rs in pool.map(_image, J, chunksize=4) for r in rs]
    res.sort(key=lambda r: r[0])
    idx = np.array([r[0] for r in res], int)
    same = int(sum((r[1] == crop[r[0]]).all() for r in res))                              # the crop cut here is the stored crop
    gm = np.stack([r[2] for r in res]) if res else np.zeros((0, S * S // 8), np.uint8)
    share = np.zeros(len(crop), np.float32)
    for r in res:
        g = np.unpackbits(r[2])[:S * S].reshape(S, S).astype(bool)
        vis = crop[r[0]] > 8
        share[r[0]] = (g & vis).sum() / max(int(vis.sum()), 1)
    np.savez_compressed(dst, idx=idx, gm=gm, share=share, aligned=aligned, crops_identical=same,
                        **{"v_" + v: (np.stack([r[3][v] for r in res]) if res else np.zeros((0, S, S), np.uint8)) for v in GEO})
    print(f"{a.set}: rows {len(crop):,}, with an EO alignment {int(aligned.sum()):,}, shots {len(J)}; rows touched by the glare map {len(idx):,} "
          f"(crop cut here = stored crop: {same} of {len(idx)}); removed share >= 0.05: {int((share >= .05).sum())}, >= 0.20: {int((share >= .2).sum())}, >= 0.50: {int((share >= .5).sum())}", flush=True)
    print("written", dst)


if __name__ == "__main__":
    main()
