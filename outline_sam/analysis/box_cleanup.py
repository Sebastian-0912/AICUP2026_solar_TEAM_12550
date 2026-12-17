"""Clean up the final outlines of one image: remove boxes that are not needed and repair boxes that are too big.

Classes are ignored, except that a box labelled hotspot / crack is never removed or changed.
"typical" = median area of the boxes of the image that are neither inside another box nor contain one (all boxes if fewer than 3).
"local size" of a box = median width / height / area of its 8 nearest boxes that are not themselves too big.

Step 1, remove (rules of the first version):
  group     box B contains >= 2 panel-sized boxes (each >= 90% inside B, area >= 0.5 x typical) that fill >= 60% of B
            -> B is one box around several panels that already have their own boxes -> remove B
  fragment  box A lies >= 90% inside a panel-sized box B (area <= 2.5 x typical), A is small (< 0.25 x B) and the small
            boxes inside B fill < 35% of it -> A is a piece of a panel (cell, reflection) -> remove A
Step 2, repair (new):
  double    a panel-sized box with a medium-sized box inside it (two boxes on one panel) -> keep the one whose area is
            closer to the local size, remove the other
  split     box B larger than 1.6 x the local area THAT HAS A PANEL-SIZED BOX INSIDE IT: take away the inner boxes, cut
            what is left into a grid of round(width / local width) x round(height / local height) cells and keep every
            cell of at least 0.4 x the local area as a new box; B is removed.
            Splitting by size alone (SPLIT_BY_SIZE = True: also boxes with nothing inside) is OFF: on train it splits 483
            good boxes (mean official credit 0.97) and lowers the panel score 0.9526 -> 0.9424. Of the 934 train boxes
            larger than 1.4 x their local area only 3 really contain two labels, so size alone is not evidence.
Anything nested that none of the rules covers is left alone and counted ("between").

Outputs: outputs/cleanup/{tables.txt, changes_test.json, index.html, {EO,IR}/*.jpg}
  train   official F1_TIoU before / after each step, and the official credit of removed and new boxes (the detector has
          seen these images, so it makes few of these errors there)
  test    counts, and a picture of every changed image: red = removed, yellow = new box from a split, orange = nested but
          left alone, green = kept
Usage (repo root, env AICUP): python analysis/box_cleanup.py
"""
import collections, glob, json, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
from shapely.geometry import box as sbox
from shapely.ops import unary_union
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import failure_analysis as fa
from poly_refine import refine
from tiou import _score_image, score, to_poly
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/cleanup")
KW = {"EO": dict(off=0.5, ring=1, clip=True), "IR": dict(off=0.0, ring=1, clip=True)}
SUB = json.load(open(sorted(glob.glob(os.path.join(ROOT, "submissions/*v10*.json")))[0]))
GT, DET = {}, {}
REMOVE = ("group", "fragment", "double", "split")
SPLIT_BY_SIZE = False


def _parts(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 0]


def cleanup(polys, labels, repair=True):
    """polys: shapely polygons of one image; labels: their classes.
    Returns (reason per index {i: group / fragment / double / split / between}, new boxes [(shapely polygon, parent index)])."""
    n = len(polys)
    if n < 2:
        return {}, []
    A = np.array([p.area for p in polys])
    B = np.array([p.bounds for p in polys])
    W, H = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
    inside = collections.defaultdict(list)                         # inside[b] = smaller boxes lying >= 90% in b
    for a in range(n):
        cand = np.where((B[:, 0] <= B[a, 2]) & (B[:, 2] >= B[a, 0]) & (B[:, 1] <= B[a, 3]) & (B[:, 3] >= B[a, 1]) & (A[a] < 0.8 * A))[0]
        for b in cand:
            if polys[a].intersection(polys[b]).area >= 0.9 * A[a]:
                inside[int(b)].append(a)
    involved = set(inside) | {a for v in inside.values() for a in v}
    clean = [i for i in range(n) if i not in involved]
    typ = float(np.median(A[clean])) if len(clean) >= 3 else float(np.median(A))
    out = {}
    # ---------- step 1: remove ----------
    for b, ins in inside.items():
        big = [a for a in ins if A[a] >= 0.5 * typ]
        small = [a for a in ins if A[a] < 0.25 * A[b]]
        fill_big = unary_union([polys[a] for a in big]).intersection(polys[b]).area / A[b] if big else 0.0
        fill_small = unary_union([polys[a] for a in small]).intersection(polys[b]).area / A[b] if small else 0.0
        if len(big) >= 2 and fill_big >= 0.6:
            out[b] = "group"
        elif small and A[b] <= 2.5 * typ and fill_small < 0.35 and not big:
            for a in small:
                out[a] = "fragment"
        else:
            out.setdefault(b, "between")
    for i in list(out):
        if labels[i] != "solar_panel" and out[i] != "between":
            out[i] = "between"                                     # never remove a box labelled hotspot / crack
    new = []
    if not repair or n < 4:
        return out, new
    # ---------- local size from the 8 nearest boxes that are not too big ----------
    alive = np.array([out.get(i) not in ("group", "fragment") for i in range(n)])
    cen = np.c_[(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2]
    ref = np.where(alive & (A <= 1.6 * typ))[0]
    if len(ref) < 3:
        return out, new
    d = np.linalg.norm(cen[:, None] - cen[ref][None], axis=2)
    lw, lh, la = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        o = [j for j in ref[np.argsort(d[i])] if j != i][:8]
        lw[i], lh[i], la[i] = np.median(W[o]), np.median(H[o]), np.median(A[o])
    # ---------- step 2: repair ----------
    for b in range(n):
        if not alive[b] or labels[b] != "solar_panel" or out.get(b) in REMOVE:
            continue
        ins = [a for a in inside.get(b, []) if alive[a] and out.get(a) not in REMOVE]
        if A[b] <= 1.6 * la[b]:
            mid = [a for a in ins if A[a] >= 0.25 * A[b] and labels[a] == "solar_panel"]
            if mid:                                                # two boxes on one panel: keep the one closer to the local size
                err = lambda i: abs(np.log(A[i] / la[b]))
                if min(err(a) for a in mid) < err(b):
                    out[b] = "double"
                else:
                    for a in mid:
                        out[a] = "double"
            continue
        big = [a for a in ins if A[a] >= 0.5 * la[b]]
        rest = polys[b].difference(unary_union([polys[a] for a in big])) if big else polys[b]
        cells = []
        for part in _parts(rest):
            if part.area < 0.4 * la[b]:
                continue
            x0, y0, x1, y1 = part.bounds
            kx, ky = max(1, int(round((x1 - x0) / lw[b]))), max(1, int(round((y1 - y0) / lh[b])))
            for ix in range(kx):
                for iy in range(ky):
                    c = part.intersection(sbox(x0 + (x1 - x0) * ix / kx, y0 + (y1 - y0) * iy / ky, x0 + (x1 - x0) * (ix + 1) / kx, y0 + (y1 - y0) * (iy + 1) / ky))
                    cells += [q for q in _parts(c) if q.area >= 0.4 * la[b]]
        if (SPLIT_BY_SIZE and len(cells) >= 2) or (big and cells):
            out[b] = "split"
            new += [(q, b) for q in cells]
        elif big and not cells:
            out[b] = "group"                                       # everything inside already has its own box
        elif b in inside:
            out.setdefault(b, "between")
    return out, new


def pts_of(q):
    q = q.simplify(0.3)
    p = [[float(x), float(y)] for x, y in list(q.exterior.coords)[:-1]]
    return p if 3 <= len(p) <= 100 else [[q.bounds[0], q.bounds[1]], [q.bounds[2], q.bounds[3]]]


def train_one(k):
    mod, stem = k.split("/")
    gray = cv2.imread(os.path.join(ROOT, "data/train", mod, "image", stem + ".jpg")).max(2)
    objs = DET.get(k, [])
    pts = [refine(gray, o["box"], **KW[mod]) for o in objs]
    P = [to_poly(p) for p in pts]
    labels = [o["label"] for o in objs]
    G = [to_poly(o["points"]) for o in GT[k]]
    before = [{"label": l, "points": p} for l, p in zip(labels, pts)]
    c1, _ = cleanup(P, labels, repair=False)
    c2, new = cleanup(P, labels)
    step1 = [x for i, x in enumerate(before) if c1.get(i) not in REMOVE]
    step2 = [x for i, x in enumerate(before) if c2.get(i) not in REMOVE] + [{"label": "solar_panel", "points": pts_of(q)} for q, _ in new]
    _, s, _ = _score_image(G, P)                                                             # class-agnostic credit, before
    keep = [i for i in range(len(P)) if c2.get(i) not in REMOVE]
    _, s2, _ = _score_image(G, [P[i] for i in keep] + [q for q, _ in new])                   # class-agnostic credit, after
    return k, before, step1, step2, [(c2[i], s[i]) for i in c2], s2[len(keep):]


def test_one(k):
    objs = SUB[k]
    P = [to_poly(o["points"]) for o in objs]
    c, new = cleanup(P, [o["label"] for o in objs])
    changed = any(v in REMOVE for v in c.values())
    if changed:
        mod, name = k.split("/")[1], os.path.basename(k)
        img = cv2.imread(os.path.join(ROOT, "data", k))
        sc = 2.0 if mod == "IR" else 1.0
        out = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) if sc != 1 else img.copy()

        def line(p, col, th):
            p = p if len(p) > 2 else [p[0], [p[1][0], p[0][1]], p[1], [p[0][0], p[1][1]]]
            cv2.polylines(out, [np.round(np.array(p, float) * sc * 8).astype(np.int32)], True, col, th, cv2.LINE_AA, 3)
        for want, col, th in ((None, (0, 255, 0), 1), ("between", (0, 165, 255), 2), ("fragment", (0, 0, 255), 2), ("double", (0, 0, 255), 2),
                              ("group", (0, 0, 255), 3), ("split", (0, 0, 255), 3)):
            for i, o in enumerate(objs):
                if c.get(i) == want:
                    line(o["points"], col, th)
        for q, _ in new:
            line(pts_of(q.buffer(-1.5 / sc)) if q.buffer(-1.5 / sc).geom_type == "Polygon" and not q.buffer(-1.5 / sc).is_empty else pts_of(q), (0, 255, 255), 2)
        cnt = collections.Counter(c.values())
        cv2.putText(out, f"{name[:-4]}  outlines {len(objs)}  removed: group {cnt['group']}, fragment {cnt['fragment']}, double {cnt['double']}  "
                         f"split {cnt['split']} -> {len(new)} new  left alone {cnt['between']}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        os.makedirs(os.path.join(OUT, mod), exist_ok=True)
        cv2.imwrite(os.path.join(OUT, mod, name), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return k, c, [(pts_of(q), b) for q, b in new], changed


def main():
    global GT, DET
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "*", "*.jpg")):                                     # pictures of an earlier run of this script
        os.remove(f)
    log = []
    P_ = lambda *a: (print(*a, flush=True), log.append(" ".join(str(x) for x in a)))
    GT = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if not k.endswith("#size")}
    raw = fa.load_pred_raw(os.path.join(ROOT, "outputs/analysis/detect"), os.path.join(ROOT, "data/train"))
    DET = fa.apply(raw, {"solar_panel": .25, "hotspot": .25, "crack": .25})
    with Pool(16) as p:
        tr = p.map(train_one, sorted(GT), chunksize=8)
        te = p.map(test_one, sorted(SUB), chunksize=8)
    # ---------- train ----------
    P_("TRAIN (detector has seen these images), corrected polygons, official F1_TIoU")
    for name, j in (("before", 1), ("after step 1 (remove)", 2), ("after step 1 + 2 (repair)", 3)):
        for sub, keys in (("all", None), ("IR", [k for k in GT if k.startswith("IR")]), ("EO", [k for k in GT if k.startswith("EO")])):
            r = score(GT, {x[0]: x[j] for x in tr}, keys)
            P_(f"   {name:26s} {sub:3s} F1_TIoU {r['F1_TIoU']:.4f}  " + "  ".join(f"{c} {r['per_class'][c]['F1']:.4f} (R {r['per_class'][c]['R']:.4f} P {r['per_class'][c]['P']:.4f}, n {r['per_class'][c]['n_pred']})" for c in r["per_class"]))
    for mod in ("IR", "EO"):
        rows = [y for x in tr if x[0].startswith(mod) for y in x[4]]
        for reason in ("group", "fragment", "double", "split", "between"):
            s = np.array([v for r_, v in rows if r_ == reason])
            if len(s):
                P_(f"   {mod} {reason:9s} boxes {len(s):4d}  mean official credit before {s.mean():.3f}  credit 0: {int((s == 0).sum())}  credit >= 0.45: {int((s >= 0.45).sum())}")
        s = np.array([v for x in tr if x[0].startswith(mod) for v in x[5]])
        if len(s):
            P_(f"   {mod} new boxes from splits {len(s):4d}  mean official credit {s.mean():.3f}  credit 0: {int((s == 0).sum())}  credit >= 0.45: {int((s >= 0.45).sum())}")
    # ---------- test ----------
    P_("TEST (no labels)")
    changes = {}
    for mod in ("IR", "EO"):
        cnt, imgs = collections.Counter(), collections.Counter()
        n = nnew = 0
        for k, c, new, _ in te:
            if f"/{mod}/" not in k:
                continue
            n += len(SUB[k])
            nnew += len(new)
            for v in set(c.values()):
                imgs[v] += 1
            cnt.update(c.values())
            rm = {str(i): v for i, v in c.items() if v in REMOVE}
            if rm:
                changes[k] = {"remove": rm, "add": [p for p, _ in new]}
        P_(f"   {mod}: outlines {n}; removed: group {cnt['group']} ({imgs['group']} images), fragment {cnt['fragment']} ({imgs['fragment']}), double {cnt['double']} ({imgs['double']}), "
           f"split {cnt['split']} ({imgs['split']}) -> {nnew} new boxes; left alone {cnt['between']} ({imgs['between']}); outlines after {n - sum(cnt[r] for r in REMOVE) + nnew}")
    json.dump(changes, open(os.path.join(OUT, "changes_test.json"), "w"))
    html = ["<!doctype html><meta charset='utf-8'><title>Box cleanup on the test images</title>",
            "<style>body{background:#111;color:#ddd;font:14px sans-serif;margin:12px}a{color:#8cf}img{width:100%;display:block}"
            ".g{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.c{background:#1c1c1c;padding:4px}b.r{color:#f55}b.o{color:#fa3}b.g1{color:#4f4}b.y{color:#ee4}</style>",
            "<h2>Box cleanup on the test images (classes not shown)</h2>",
            "<p><b class=r>red</b> = removed (thick: box around several panels, or a too-big box that is split; thin: small piece inside a panel, or second box on one panel) · "
            "<b class=y>yellow</b> = new box from a split (drawn slightly inside its true edge) · <b class=o>orange</b> = nested but left alone · <b class=g1>green</b> = kept. "
            "Rules, not ground truth. Only changed images are shown; most changes first.</p>"]
    for mod in ("IR", "EO"):
        R = sorted([(k, collections.Counter(c.values()), len(new)) for k, c, new, ch in te if ch and f"/{mod}/" in k], key=lambda x: -sum(x[1][r] for r in REMOVE))
        html.append(f"<h3 id='{mod}'>{mod}: {len(R)} images · <a href='#IR'>IR</a> · <a href='#EO'>EO</a></h3><div class=g>")
        for k, c, nn in R:
            name = os.path.basename(k)
            html.append(f"<div class=c><a href='{mod}/{name}' target=_blank><img loading=lazy src='{mod}/{name}'></a>"
                        f"<div>{name[:-4]} · <b class=r>group {c['group']} · fragment {c['fragment']} · double {c['double']} · split {c['split']}</b> → <b class=y>{nn} new</b> · <b class=o>left alone {c['between']}</b></div></div>")
        html.append("</div>")
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(html))
    open(os.path.join(OUT, "tables.txt"), "w").write("\n".join(log) + "\n")
    P_("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
