"""P0 audit: the 265 hotspot predictions that v06 removed from false-colour test IR images (v04 hotspot -> v06 solar_panel).

Reads only existing artifacts (nothing is recomputed or overwritten):
  detections  baseline/outputs/detections.json (v01), outputs/v4, outputs/v6, outputs/v7 (= labels of v09)
  scores      outputs/hs_cls/test_scores.json (ResNet), outputs/dino/IR_test_scores.json (DINOv3), outputs/v7/domain_scores.json
  features    outputs/hs_domain/feat_test.npz (hand-made features of every test IR box), outputs/crops/IR/test.npz
Writes outputs/p0/audit/: removed_colour.csv, tables.txt (stdout), contact sheets, palette check.
Groups are defined by MEASURED quantities (z-scores, position of the hottest cell-sized area), not by a judgement of true / false.
Usage (repo root, env AICUP): python analysis/p0_audit_removed.py
"""
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hs_domain import NAMES, ROOT, extract  # noqa: E402

OUT = os.path.join(ROOT, "outputs/p0/audit")
Q = (5, 25, 50, 75, 95)


def qline(v):
    v = np.asarray(v, float)
    return "  ".join(f"{np.percentile(v, q):8.3f}" for q in Q) if len(v) else "  (none)"


_YY, _XX = np.mgrid[0:96, 0:96].astype(np.float32)


def plane_feats(c):
    """gray crop 96x96 -> (gap after removing the best-fitting plane, brightness range of that plane, share of the panel that is hot after removal)"""
    g = c.astype(np.float32)
    V = cv2.erode((c > 8).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
    if V.sum() < 300:
        V = c > 8
    if V.sum() < 50:
        return 0.0, 0.0, 0.0
    co = np.linalg.lstsq(np.c_[_XX[V], _YY[V], np.ones(int(V.sum()))], g[V], rcond=None)[0]
    pl = _XX * co[0] + _YY * co[1] + co[2]
    r = (g - pl)[V]
    dg = float(np.percentile(r, 99) - np.median(r))
    return dg, float(pl[V].max() - pl[V].min()), float(((g - pl > np.median(r) + 0.5 * dg) & V).sum() / V.sum())


def load():
    z = np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))
    meta = json.loads(str(z["meta"]))
    crops = z["crop"]
    res = json.load(open(os.path.join(ROOT, "outputs/hs_cls/test_scores.json")))
    dino = json.load(open(os.path.join(ROOT, "outputs/dino/IR_test_scores.json")))
    dom = json.load(open(os.path.join(ROOT, "outputs/v7/domain_scores.json")))
    D = {n: json.load(open(os.path.join(ROOT, p))) for n, p in (("v01", "baseline/outputs/detections.json"), ("v04", "outputs/v4/detections.json"),
                                                               ("v06", "outputs/v6/detections.json"), ("v09", "outputs/v7/detections.json"))}
    F, M2 = extract("test", ["orig"])
    F = F["orig"]
    rows = []
    for i, m in enumerate(meta):
        assert m["key"] == res[i]["key"] == dino[i]["key"] == dom[i]["key"] and m["idx"] == res[i]["idx"] == dino[i]["idx"] == dom[i]["idx"]
        o = {n: D[n][m["key"]]["objects"][m["idx"]] for n in D}
        b = m["box"]
        dgap, prange, dshare = plane_feats(crops[i])
        rows.append(dict(i=i, dgap=dgap, prange=prange, dshare=dshare, key=m["key"], image=os.path.basename(m["key"])[:-4], idx=m["idx"], colour=m["colour"], box=b,
                         w=b[2] - b[0], h=b[3] - b[1], size=float(np.sqrt(max(b[2] - b[0], 1) * max(b[3] - b[1], 1))),
                         conf=o["v04"].get("conf", float("nan")), **{n: o[n]["label"] for n in D},
                         res=res[i]["score"], dino=dino[i]["score"], dom=dom[i]["score"], gap_z=dom[i]["gap_z"], strip_z=dom[i]["strip_z"],
                         gap_raw=float(F[i, NAMES.index("gap_raw")]), pos_short=float(F[i, NAMES.index("pos_short")]),
                         pos_long=float(F[i, NAMES.index("pos_long")]), share=float(F[i, NAMES.index("share")])))
    return rows, crops


def group(r):
    """measured visual-characteristic group of one box (gray crop, 96 x 96)"""
    if r["dgap"] < 35:
        return "G smooth gradient: after removing the best-fitting plane the gap is below 35 gray levels"
    if r["dshare"] < 0.06:
        return "P compact spot: gap >= 35 after removing the plane, hot area below 6% of the panel"
    return "B broad warm area: gap >= 35 after removing the plane, hot area 6% of the panel or more"


def weak(r):
    return r["gap_z"] < 2 and r["strip_z"] < 3


def palette():
    """empirical palette from the false-colour test images (same method as analysis/palette_recover.py), per-image fit, monotonicity"""
    import glob
    px, per_img = [], []
    files = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data/test/IR/image/*.jpg"))):
        bgr = cv2.imread(f)
        a = bgr.astype(np.int16)
        if (np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) / 2 <= 2:
            continue
        rgb = bgr[..., ::-1].astype(np.float32)
        y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        vis = cv2.erode((rgb.max(2) > 20).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        sd = np.sqrt(np.maximum(cv2.blur(y * y, (5, 5)) - cv2.blur(y, (5, 5)) ** 2, 0))
        m = vis & (sd < 2.0)
        px.append(np.concatenate([rgb[m], y[m][:, None]], 1))
        files.append(os.path.basename(f))
    P = np.concatenate(px)
    yb = np.clip(np.round(P[:, 3]).astype(int), 0, 255)
    lut = np.full((256, 3), np.nan, np.float32)
    stat = []
    for v in range(256):
        c = P[yb == v, :3]
        if len(c) < 200:
            continue
        med = np.median(c, 0)
        lut[v] = med
        d = np.linalg.norm(c - med, axis=1)
        stat.append((v, len(c), np.median(d), np.percentile(d, 95)))
    ok = ~np.isnan(lut[:, 0])
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), np.where(ok)[0], lut[ok, c])
    for f, p in zip(files, px):                                   # does every image follow the same palette?
        d = np.linalg.norm(p[:, :3] - lut[np.clip(np.round(p[:, 3]).astype(int), 0, 255)], axis=1)
        per_img.append((f, len(p), float(np.median(d)), float(np.percentile(d, 95))))
    lab = cv2.cvtColor(lut[None].astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    lab[:, 0] *= 100 / 255
    lab[:, 1:] -= 128
    de = np.r_[0, np.linalg.norm(np.diff(lab, axis=0), axis=1)]   # colour change (CIELAB distance) per gray level
    return lut, np.array(stat), per_img, de, (np.where(ok)[0].min(), np.where(ok)[0].max())


def tile(r, crops):
    bgr = cv2.imread(os.path.join(ROOT, "data", r["key"]))
    gray = cv2.imread(os.path.join(ROOT, "baseline/outputs/test_IR_gray", os.path.basename(r["key"])), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = [int(round(v)) for v in r["box"]]
    Hh, Ww = gray.shape

    def cr(img):
        c = img[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
        if c.shape[1] > c.shape[0]:
            c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
        return cv2.resize(c, (96, 152), interpolation=cv2.INTER_CUBIC)
    # context: the box with its neighbours (2.2 x the box size), original colours, box outlined
    s = 2.2 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    f = 152 / s
    Mx = np.float32([[f, 0, -(cx - s / 2) * f], [0, f, -(cy - s / 2) * f]])
    ctx = cv2.warpAffine(bgr, Mx, (152, 152), flags=cv2.INTER_CUBIC)
    p0 = (int((x0 - cx + s / 2) * f), int((y0 - cy + s / 2) * f))
    p1 = (int((x1 - cx + s / 2) * f), int((y1 - cy + s / 2) * f))
    cv2.rectangle(ctx, p0, p1, (255, 255, 255), 1)
    pics = np.hstack([ctx, np.zeros((152, 4, 3), np.uint8), cr(bgr), np.zeros((152, 4, 3), np.uint8), cv2.cvtColor(cr(gray), cv2.COLOR_GRAY2BGR)])
    bar = np.zeros((62, pics.shape[1], 3), np.uint8)
    for j, t in enumerate((f"{r['image']} #{r['idx']}  {r['w']:.0f}x{r['h']:.0f}px",
                           f"detector: {r['v01']} conf {r['conf']:.2f}",
                           f"ResNet {r['res']:.2f} DINO {r['dino']:.2f} hand {r['dom']:.2f}",
                           f"gap_z {r['gap_z']:.1f} strip_z {r['strip_z']:.1f} gap {r['gap_raw']:.0f}>{r['dgap']:.0f}")):
        cv2.putText(bar, t, (3, 13 + 15 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([pics, bar, np.zeros((6, pics.shape[1], 3), np.uint8)])


def sheets(rows, crops, name, title, per=40, cols=5):
    paths = []
    for s in range(0, len(rows), per):
        ts = [tile(r, crops) for r in rows[s:s + per]]
        w = ts[0].shape[1] + 8
        ts = [np.hstack([t, np.zeros((t.shape[0], 8, 3), np.uint8)]) for t in ts]
        while len(ts) % cols:
            ts.append(np.zeros_like(ts[0]))
        head = np.zeros((40, cols * w, 3), np.uint8)
        cv2.putText(head, f"{title}  ({s + 1}-{min(s + per, len(rows))} of {len(rows)})", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(head, "per item: neighbourhood in original colours (box outlined) | panel crop, original colours | panel crop, gray conversion.  gap a>b = raw gap > gap after removing a plane", (6, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
        img = np.vstack([head] + [np.hstack(ts[i:i + cols]) for i in range(0, len(ts), cols)])
        p = os.path.join(OUT, f"{name}_{s // per + 1:02d}.jpg")
        cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        paths.append(p)
    return paths


def contrast(r, lut, de_cum):
    """local contrast of the hottest 1% against the panel body: in gray levels, in CIELAB colour distance, and deviation from the palette"""
    bgr = cv2.imread(os.path.join(ROOT, "data", r["key"]))
    x0, y0, x1, y1 = [int(round(v)) for v in r["box"]]
    c = bgr[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
    rgb = c[..., ::-1].astype(np.float32)
    y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    V = rgb.max(2) > 20
    if V.sum() < 30:
        return None
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    yv = y[V]
    med, p99 = np.median(yv), np.percentile(yv, 99)
    hot, body = V & (y >= p99), V & (np.abs(y - med) <= 3)
    dE = float(np.linalg.norm(lab[hot].mean(0) - lab[body].mean(0)))
    resid = np.linalg.norm(rgb - lut[np.clip(np.round(y).astype(int), 0, 255)], axis=2)
    return dict(dY=float(p99 - med), dE=dE, med=float(med), p99=float(p99), resid_all=float(np.median(resid[V])), resid_hot=float(np.median(resid[hot])),
                dS=float(de_cum[int(round(p99))] - de_cum[int(round(med))]))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, crops = load()
    ir = collections.defaultdict(list)
    for r in rows:
        ir[r["key"]].append(r)
    print(f"test IR boxes {len(rows)} in {len(ir)} images; false-colour images {len({r['key'] for r in rows if r['colour']})}, gray images {len({r['key'] for r in rows if not r['colour']})}")
    print("(96 test IR images have no box at all in v04)" if len(ir) < 696 else "")

    print("\n=== [6] hotspot predictions per version, split by image type ===")
    for col, nm in ((False, "gray"), (True, "false-colour")):
        R = [r for r in rows if r["colour"] == col]
        n = {v: sum(r[v] == "hotspot" for r in R) for v in ("v01", "v04", "v06", "v09")}
        img = {v: len({r["key"] for r in R if r[v] == "hotspot"}) for v in n}
        print(f"{nm:13} boxes {len(R):6}  hotspots v01 {n['v01']} / v04 {n['v04']} / v06 {n['v06']} / v09 {n['v09']}   images with >= 1 hotspot: " + " / ".join(str(img[v]) for v in n))
        for a, b in (("v01", "v04"), ("v04", "v06"), ("v06", "v09")):
            kept = sum(r[a] == "hotspot" and r[b] == "hotspot" for r in R)
            drop = sum(r[a] == "hotspot" and r[b] != "hotspot" for r in R)
            add = sum(r[a] != "hotspot" and r[b] == "hotspot" for r in R)
            print(f"      {a} -> {b}: kept {kept}, removed {drop}, added {add}")

    rem = [r for r in rows if r["colour"] and r["v04"] == "hotspot" and r["v06"] != "hotspot"]
    kept = [r for r in rows if r["colour"] and r["v04"] == "hotspot" and r["v06"] == "hotspot"]
    added = [r for r in rows if r["colour"] and r["v04"] != "hotspot" and r["v06"] == "hotspot"]
    pan = [r for r in rows if r["colour"] and r["v04"] == "solar_panel" and r["v06"] == "solar_panel"]
    gkept = [r for r in rows if not r["colour"] and r["v04"] == "hotspot" and r["v06"] == "hotspot"]
    grem = [r for r in rows if not r["colour"] and r["v04"] == "hotspot" and r["v06"] != "hotspot"]
    sets = (("removed colour (v04 hotspot -> v06 panel)", rem), ("kept colour hotspots", kept), ("added colour hotspots", added),
            ("colour panels (never hotspot)", pan), ("removed gray", grem), ("kept gray hotspots", gkept))
    print("\n=== [1] why removed: rule check ===")
    mx = np.array([max(r["res"], r["dino"]) for r in rem])
    print(f"removed colour boxes: {len(rem)}; all have max(ResNet, DINOv3) < 0.3: {bool((mx < 0.3).all())} (largest max = {mx.max():.3f})")
    print(f"kept colour hotspots: {len(kept)}; all have max >= 0.3: {bool((np.array([max(r['res'], r['dino']) for r in kept]) >= 0.3).all())}")
    print(f"   of the kept: ResNet >= 0.3 in {sum(r['res'] >= .3 for r in kept)}, DINOv3 >= 0.3 in {sum(r['dino'] >= .3 for r in kept)}, both in {sum(r['res'] >= .3 and r['dino'] >= .3 for r in kept)}")
    print(f"   all removed boxes were 'hotspot' in v01 (detector): {all(r['v01'] == 'hotspot' for r in rem)}")

    print("\n=== [2] distributions (percentiles 5 / 25 / 50 / 75 / 95) ===")
    for field, label in (("conf", "detector confidence"), ("res", "ResNet score"), ("dino", "DINOv3 score"), ("dom", "hand-made score"),
                         ("gap_z", "gap_z"), ("strip_z", "strip_z"), ("gap_raw", "raw gap (gray levels)"), ("dgap", "gap after removing the best-fitting plane (gray levels)"),
                         ("prange", "brightness range of that plane (gray levels)"), ("dshare", "hot-area share after removing the plane"),
                         ("size", "panel size sqrt(w*h) px")):
        print(f"{label}")
        for nm, S in sets:
            print(f"   {nm:44} n={len(S):5}  {qline([r[field] for r in S])}")
    print("score bands of the removed colour boxes:")
    for field in ("res", "dino", "dom"):
        v = np.array([r[field] for r in rem])
        print(f"   {field:5}: <0.01 {int((v < .01).sum())}, 0.01-0.1 {int(((v >= .01) & (v < .1)).sum())}, 0.1-0.3 {int(((v >= .1) & (v < .3)).sum())}, >=0.3 {int((v >= .3).sum())}, >=0.5 {int((v >= .5).sum())}, >=0.99 {int((v >= .99).sum())}")
    print("image IDs of the removed colour boxes:")
    cnt = collections.Counter(r["image"] for r in rem)
    ids = sorted(int(k.split("_")[1]) for k in cnt)
    runs, s = [], ids[0]
    for a, b in zip(ids, ids[1:] + [None]):
        if b is None or b - a > 3:
            runs.append((s, a)); s = b
    print(f"   {len(cnt)} images of the 200 false-colour images; per image: " + ", ".join(f"{k} box{'es' if k > 1 else ''}: {v} images" for k, v in sorted(collections.Counter(cnt.values()).items())))
    print(f"   image-number range {ids[0]}..{ids[-1]}; {len(runs)} runs of nearby numbers (gap <= 3): " + ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in runs[:40]) + (" ..." if len(runs) > 40 else ""))
    allc = collections.Counter(r["image"] for r in rows if r["colour"])
    print(f"   false-colour images where every v04 hotspot was removed: {sum(1 for k in cnt if not any(r['image'] == k for r in kept))}; where some were kept: {sum(1 for k in cnt if any(r['image'] == k for r in kept))}")
    print(f"   panels per false-colour image (median): {np.median(list(allc.values())):.0f}")

    print("\n=== [4] measured groups ===")
    for nm, S in sets[:3] + sets[4:]:
        g = collections.Counter(group(r) for r in S)
        print(f"{nm} (n={len(S)}); not standing out among the image's panels (gap_z < 2 and strip_z < 3): {sum(weak(r) for r in S)}")
        for k in sorted(g):
            print(f"   {g[k]:4} ({g[k] / max(len(S), 1):4.0%})  {k}")
    S = [r for r in rows if r["colour"] and r["v04"] == "solar_panel"]
    g = collections.Counter(group(r) for r in S)
    print(f"all false-colour boxes that v04 calls solar_panel (n={len(S)})")
    for k in sorted(g):
        print(f"   {g[k]:5} ({g[k] / len(S):4.0%})  {k}")
    print("DINOv3 score >= 0.3 (the value that decided keep / remove in false-colour images):")
    for nm, S in (("v04 hotspots, false-colour", [r for r in rows if r["colour"] and r["v04"] == "hotspot"]), ("v04 panels, false-colour", S),
                  ("v04 hotspots, gray", [r for r in rows if not r["colour"] and r["v04"] == "hotspot"]), ("v04 panels, gray", [r for r in rows if not r["colour"] and r["v04"] == "solar_panel"])):
        print(f"   {nm:28} {sum(r['dino'] >= .3 for r in S):5} of {len(S):5} = {np.mean([r['dino'] >= .3 for r in S]):.1%};   ResNet >= 0.3: {sum(r['res'] >= .3 for r in S)} = {np.mean([r['res'] >= .3 for r in S]):.1%}")

    print("\n=== [5] does the gray conversion lose what the colours show? ===")
    lut, stat, per_img, de, rng = palette()
    np.save(os.path.join(OUT, "palette_lut.npy"), lut)
    print(f"palette from {len(per_img)} false-colour images; gray levels with data {rng[0]}..{rng[1]}")
    print(f"   colours found at one gray level: median distance from that level's median colour = {np.median(stat[:, 2]):.1f} (RGB units), "
          f"95th percentile over levels of the 95% distance = {np.percentile(stat[:, 3], 95):.1f}")
    pm = np.array([p[2] for p in per_img]); p95 = np.array([p[3] for p in per_img])
    print(f"   per image, distance of its pixels from the common palette: median over images {np.median(pm):.1f}, worst image median {pm.max():.1f}; 95% distance: median {np.median(p95):.1f}, worst {p95.max():.1f}")
    print(f"   images whose median distance exceeds 3x the typical value: {int((pm > 3 * np.median(pm)).sum())}")
    dy = np.diff(lut @ np.array([0.299, 0.587, 0.114], np.float32))
    print(f"   luminance of the palette colour at gray level v+1 minus at v: min {dy[rng[0]:rng[1]].min():.2f}, max {dy[rng[0]:rng[1]].max():.2f} (all > 0 = strictly increasing)")
    cum = np.cumsum(de)
    print("   colour change (CIELAB distance) per gray level, by range of gray:")
    for a, b in ((rng[0], 60), (60, 100), (100, 140), (140, 180), (180, 220), (220, rng[1])):
        print(f"      gray {a:3}-{b:3}: {(cum[b] - cum[a]) / (b - a):.2f} per level")
    C = {}
    for nm, S in (("removed colour", rem), ("kept colour", kept), ("colour panels (sample 800)", [pan[i] for i in np.random.default_rng(0).choice(len(pan), 800, replace=False)])):
        C[nm] = [c for c in (contrast(r, lut, cum) for r in S) if c]
    print("   local contrast of the hottest 1% of a box against its body (percentiles 5 / 25 / 50 / 75 / 95):")
    for k, lab in (("dY", "in gray levels"), ("dE", "as colour distance (CIELAB)"), ("med", "gray level of the panel body"), ("p99", "gray level of the hottest 1%"),
                   ("resid_all", "distance of the box's pixels from the palette"), ("resid_hot", "same, hottest 1% only")):
        print(f"   {lab}")
        for nm in C:
            print(f"      {nm:28} n={len(C[nm]):4}  {qline([c[k] for c in C[nm]])}")
    r_ = np.array([[c["dY"], c["dE"]] for c in C["removed colour"]])
    k_ = np.array([[c["dY"], c["dE"]] for c in C["kept colour"]])
    print(f"   removed boxes: rank correlation of gray contrast and colour contrast = {np.corrcoef(r_[:, 0].argsort().argsort(), r_[:, 1].argsort().argsort())[0, 1]:.2f}")
    print(f"   removed boxes with colour contrast above the median of the KEPT hotspots ({np.median(k_[:, 1]):.1f}): {int((r_[:, 1] > np.median(k_[:, 1])).sum())} of {len(r_)};"
          f" with gray contrast above the kept median ({np.median(k_[:, 0]):.1f}): {int((r_[:, 0] > np.median(k_[:, 0])).sum())}")
    ratio = r_[:, 1] / np.maximum(r_[:, 0], 1)
    print(f"   colour contrast per gray level of contrast: removed median {np.median(ratio):.2f}, kept median {np.median(k_[:, 1] / np.maximum(k_[:, 0], 1)):.2f}")

    # csv + contact sheets
    with open(os.path.join(OUT, "removed_colour.csv"), "w", newline="") as f:
        w = csv.writer(f)
        cols = ["image", "idx", "group", "x0", "y0", "x1", "y1", "size", "conf", "v01", "v04", "v06", "v09", "res", "dino", "dom", "gap_z", "strip_z", "gap_raw", "pos_short", "pos_long", "dgap", "prange", "dshare"]
        w.writerow(cols)
        for r in rem:
            w.writerow([r["image"], r["idx"], group(r)[0], *[round(v, 1) for v in r["box"]], round(r["size"], 1), r["conf"], r["v01"], r["v04"], r["v06"], r["v09"],
                        *[round(r[k], 4) for k in ("res", "dino", "dom", "gap_z", "strip_z", "gap_raw", "pos_short", "pos_long", "dgap", "prange", "dshare")]])
    print("\ncontact sheets:")
    for letter in "PBG":
        S = sorted([r for r in rem if group(r)[0] == letter], key=lambda r: (r["image"], r["idx"]))
        if S:
            for p in sheets(S, crops, f"removed_colour_{letter}", "REMOVED false-colour hotspots, group " + group(S[0])):
                print("  ", os.path.relpath(p, ROOT))
    for nm, S in (("kept_colour", kept), ("added_colour", added)):
        S = sorted(S, key=lambda r: (r["image"], r["idx"]))
        for p in sheets(S[:80], crops, nm, nm.replace("_", " ") + " hotspots (for comparison)"):
            print("  ", os.path.relpath(p, ROOT))


if __name__ == "__main__":
    main()
