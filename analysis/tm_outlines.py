"""Our labels on the teammate's outlines (2026-12-02).

The teammate's file (data/external/teammate/20261202_v41_frozen-sam-ensemble_localization-probe.json, from the shared drive; his
method: outlines from a frozen SAM ensemble) has outlines that follow tilted modules, where our detector gives upright boxes.
Its hotspot / crack labels are his own and much fewer than ours (129 hotspots), so the file itself is not a candidate: only its
outlines are used. Check and evidence: doc/teammate_outlines_report_2026-12-02.md.

Automatic rule, per image (no label of the teammate's file is read):
  1. pair our outlines with his, one to one, by IoU from high to low, pairs with IoU >= 0.3;
  2. a paired object keeps OUR label and sentence and takes HIS outline; a paired crack keeps our outline too (our crack outlines
     score 0.973 on the leaderboard, near the ceiling; the two outlines agree with a median IoU of 0.987, so nothing to gain);
  3. an outline only we have: a module box is dropped if at least half of its area lies inside his outlines (he explains that area
     with other outlines: our box is a duplicate or a piece); otherwise it stays. Hotspots and cracks always stay ...
  4. ... except a hotspot outline larger than 3 x the median module of its image, which is dropped (the largest training hotspot is
     2.4 modules; v45 has four such outlines of 19 to 26 modules);
  5. an outline only he has is added as a module if less than half of its area is covered by the outlines chosen so far and its
     area is at least 0.3 x the median module of the image (modules we miss, mostly at the image border).
  6. per image, the result of steps 1 to 5 is used only if its ERROR AREA is lower than that of our own outlines by more than
     0.5 points; otherwise the image keeps our outlines (step 4 is applied in every image).
Error area (label-free): the visible pixels of an image are exactly the union of the true outlines, and true outlines do not
overlap (plan/05_failure_findings.md). So outline area on black pixels + visible pixels in no outline + pixels in two or more
outlines, as a share of the visible pixels, is area that must be wrong. On the training images, for two outline sets of the same
image, the set with the lower error area has the higher true module score in 100% (EO) and 98% (thermal) of the images where the
difference exceeds 0.5 points (rank correlation of the two differences -0.97 / -0.94).
--no-select: step 6 off (his outlines in every image). --min-tilt D: steps 1 to 5 only on images whose modules are tilted by at
least D degrees (analysis/rotation_check.py).
--tm FILE: the teammate's outline file. Default since 2026-12-03: his second file (SAM2 + SAM3, data/external/teammate/20261203_v42_sam2-sam3_latest-localization.json),
which is better than the first in every image group (doc/teammate_outlines_second_file_2026-12-03.md). v51 / v52 used the first file (TM).
Usage (repo root, env AICUP): python analysis/tm_outlines.py --base v45 --name <file name> [--no-select] [--min-tilt 5] [--tm FILE]
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
from shapely.ops import unary_union
from shapely.strtree import STRtree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiou import to_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TM = os.path.join(ROOT, "data/external/teammate/20261202_v41_frozen-sam-ensemble_localization-probe.json")
TM2 = os.path.join(ROOT, "data/external/teammate/20261203_v42_sam2-sam3_latest-localization.json")   # his second file (SAM2 + SAM3): THE outline source since 2026-12-03 (user's decision)
PAIR_IOU, COVER, BIG_HS, MIN_ADD, MARGIN = 0.3, 0.5, 3.0, 0.3, 0.005


def pair(A, B):
    """A, B lists of shapely polygons -> list of (i, j, iou), one to one, IoU from high to low"""
    c = []
    if A and B:
        tree = STRtree(B)
        for i, a in enumerate(A):
            for j in tree.query(a):
                inter = a.intersection(B[j]).area
                if inter > 0:
                    c.append((inter / (a.area + B[j].area - inter), i, int(j)))
    c.sort(key=lambda t: (-t[0], t[1], t[2]))
    ua, ub, out = set(), set(), []
    for iou, i, j in c:
        if iou >= PAIR_IOU and i not in ua and j not in ub:
            ua.add(i); ub.add(j); out.append((i, j, iou))
    return out


def error_area(img, objs, ss=2):
    """share of the visible pixels that is outline on black + visible in no outline + in two or more outlines (2 x supersampled)"""
    vis = cv2.resize((img.max(2) > 8).astype(np.uint8), None, fx=ss, fy=ss, interpolation=cv2.INTER_NEAREST) > 0
    H, W = vis.shape
    cnt = np.zeros((H, W), np.uint8)
    for o in objs:
        p = np.array(o["points"], float)
        if len(p) == 2:
            p = np.array([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[1, 0], p[1, 1]], [p[0, 0], p[1, 1]]])
        q = np.round(p * ss).astype(np.int32)
        x0, y0 = max(int(q[:, 0].min()), 0), max(int(q[:, 1].min()), 0)
        x1, y1 = min(int(q[:, 0].max()) + 1, W), min(int(q[:, 1].max()) + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [q - [x0, y0]], 1)
        cnt[y0:y1, x0:x1] += m
    return float((((cnt > 0) & ~vis).sum() + (vis & (cnt == 0)).sum() + (cnt > 1).sum()) / max(int(vis.sum()), 1))


def drop_big_hotspots(objs):
    P = [to_poly(o["points"]) for o in objs]
    pa = [p.area for o, p in zip(objs, P) if o["label"] == "solar_panel"]
    med = float(np.median(pa)) if pa else 0.0
    keep = [o for o, p in zip(objs, P) if not (o["label"] == "hotspot" and med > 0 and p.area > BIG_HS * med)]
    return keep, len(objs) - len(keep)


def _one(a):
    cv2.setNumThreads(1)
    key, ours, his, select, swap = a
    base, nbig = drop_big_hotspots(ours)
    st0 = dict(swapped=0, kept=len(base), dropped=0, big_hs=nbig, added=0, used=0, e_ours=float("nan"), e_new=float("nan"))
    if not swap:
        return base, st0
    new, st = merge_image((ours, his))
    if select:
        img = cv2.imread(os.path.join(ROOT, "data", key))
        st0["e_ours"], st["e_new"] = error_area(img, base), error_area(img, new)
        st["e_ours"] = st0["e_ours"]
        if not st["e_new"] < st0["e_ours"] - MARGIN:
            st0["e_new"] = st["e_new"]
            return base, st0
    return new, dict(st, used=1)


def merge_image(a):
    ours, his = a
    A, B = [to_poly(o["points"]) for o in ours], [to_poly(o["points"]) for o in his]
    P = {i: (j, iou) for i, j, iou in pair(A, B)}
    used = {j for j, _ in P.values()}
    UB = unary_union(B) if B else None
    med = float(np.median([b.area for b in B])) if B else 0.0
    out, chosen, st = [], [], dict(swapped=0, kept=0, dropped=0, big_hs=0, added=0)
    for i, o in enumerate(ours):
        if i in P and o["label"] == "crack":                                           # our crack outlines are confirmed by the leaderboard (0.973)
            out.append(o); chosen.append(A[i]); st["kept"] += 1
        elif i in P:
            o = dict(o, points=[[float(x), float(y)] for x, y in his[P[i][0]]["points"]])
            out.append(o); chosen.append(B[P[i][0]]); st["swapped"] += 1
        elif o["label"] == "solar_panel" and UB is not None and A[i].intersection(UB).area >= COVER * A[i].area:
            st["dropped"] += 1
        elif o["label"] == "hotspot" and med > 0 and A[i].area > BIG_HS * med:
            st["big_hs"] += 1
        else:
            out.append(o); chosen.append(A[i]); st["kept"] += 1
    for j, b in enumerate(B):
        if j in used or b.area < MIN_ADD * med:
            continue
        U = unary_union(chosen) if chosen else None
        if U is None or b.intersection(U).area < COVER * b.area:
            out.append({"label": "solar_panel", "points": [[float(x), float(y)] for x, y in his[j]["points"]]})
            chosen.append(b); st["added"] += 1
    return out, st


def merge(ours, tm, keys=None, select=True):
    """-> (submission dict, totals, per-image records). Images not in `keys` keep our outlines (large hotspot outlines dropped)."""
    ks = set(ours) if keys is None else set(keys)
    with Pool(20) as p:
        R = p.map(_one, [(k, ours[k], tm[k], select, k in ks) for k in sorted(ours)], chunksize=8)
    sub, tot, per = {}, dict(swapped=0, kept=0, dropped=0, big_hs=0, added=0, used=0), {}
    for k, (o, st) in zip(sorted(ours), R):
        sub[k], per[k] = o, st
        for x in tot:
            tot[x] += st[x]
    return {k: sub[k] for k in ours}, tot, per


def tilts():
    import csv
    return {f"test/{r['modality']}/image/{r['image']}.jpg": float(r["tilt"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/boxrisk/per_image.csv")))}


def main():
    import sub_build as sb
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v45")
    ap.add_argument("--name", required=True)
    ap.add_argument("--min-tilt", type=float, default=0.0)
    ap.add_argument("--no-select", action="store_true")
    ap.add_argument("--tm", default=TM2, help="the teammate's outline file (default: his second file; v51 / v52 were built with his first file, TM)")
    a = ap.parse_args()
    f = glob.glob(os.path.join(ROOT, "submissions", f"*_{a.base}_*.json"))[0]
    ours, tm = json.load(open(f, encoding="utf-8")), json.load(open(os.path.join(ROOT, a.tm), encoding="utf-8"))
    assert set(ours) == set(tm)
    keys = None
    if a.min_tilt > 0:
        t = tilts()
        keys = [k for k in ours if t[k] >= a.min_tilt]
    sub, tot, per = merge(ours, tm, keys, not a.no_select)
    ver = a.name.split("_")[1]
    sb.write(sub, a.name, os.path.join(ROOT, "outputs", ver))
    json.dump(per, open(os.path.join(ROOT, "outputs", ver, "per_image.json"), "w"))
    t = tilts()
    kind = lambda k: "EO" if "/EO/" in k else "thermal"
    L = [f"`{os.path.basename(f)}` -> `{a.name}`", "", f"Totals: {tot}. Objects before {sb.counts(ours)}, after {sb.counts(sub)}.", "",
         "| images | n | images that take the teammate's outlines | error area before (mean of images) | after |", "|---|---|---|---|---|"]
    for g in ("EO upright", "EO tilted", "thermal upright", "thermal tilted"):
        ks = [k for k in per if kind(k) == g.split()[0] and (t[k] >= 5) == g.endswith("tilted")]
        eo, en = np.array([per[k]["e_ours"] for k in ks]), np.array([per[k]["e_new"] if per[k]["used"] else per[k]["e_ours"] for k in ks])
        L.append(f"| {g} | {len(ks)} | {sum(per[k]['used'] for k in ks)} | {np.nanmean(eo):.2%} | {np.nanmean(en):.2%} |")
    open(os.path.join(ROOT, "outputs", ver, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
