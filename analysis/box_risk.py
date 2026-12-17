"""Where could module boxes be missing or wrong in the current submission? A label-free check of every test image.

Fact used (analysis/missed_panels.py): in this data set the visible, non-black pixels of an image are the modules; everything else is
masked black. So visible area that no outline covers is a missed module (or part of one), and an outline much larger than its
neighbours is probably two modules in one box.
Per image, from the outlines of one submission file:
  uncovered   connected visible regions outside every outline, after an opening that removes the thin slivers along outlines, with an
              area of at least 0.4 x the median outline area of the image; 'missed modules' = their area / median area, rounded, at least 1
  large       outlines with an area above 1.6 x the median of their 8 nearest outlines (likely two modules in one box)
  small       outlines below 0.55 x that median (likely a piece of a module)
  share       covered visible pixels / visible pixels
  tilt        angle between the module edges and the image axes (analysis/rotation_check.py: direction of the borders of the visible
              area), 0 to 45 degrees. The detector gives upright boxes, so on tilted images the outlines are unreliable even when
              the visible area is covered.
What I found by looking at flagged images: 'large' and 'small' are mostly false alarms (modules cut by the image border or by the
mask look small, their neighbours then look large). The reliable signs are uncovered area and tilt; the gallery is ordered by them.
Calibration on the TRAINING images (boxes of the bundled detector, which was trained on them: its misses are a lower bound):
the same counts next to the true number of missed labelled modules, and the official panel score of the image group.
Outputs: outputs/boxrisk/summary.md, per_image.csv, index.html + pictures of the images with the most flags
         (gallery server: http://localhost:8765/boxrisk/index.html)
Usage (repo root, env AICUP): python analysis/box_risk.py [--version v41]
"""
import argparse, csv, glob, json, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/boxrisk")
_G = {}


def measure(img, polys):
    """img BGR, polys list of (n, 2) float arrays -> dict of counts, list of uncovered regions (x, y, w, h, est), per-outline size ratio"""
    vis = img.max(2) > 8
    cov = np.zeros(vis.shape, np.uint8)
    for p in polys:
        cv2.fillPoly(cov, [np.round(p).astype(np.int32)], 1)
    B = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in polys], float).reshape(-1, 4)
    area = np.array([cv2.contourArea(p.astype(np.float32)) for p in polys]) if polys else np.zeros(0)
    med = float(np.median(area)) if len(area) else 0.0
    hl = []
    if med > 0:
        k = max(3, int(0.12 * np.sqrt(med)))
        unc = cv2.morphologyEx((vis & (cov == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(unc, connectivity=4)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a >= 0.4 * med:
                hl.append((int(x), int(y), int(w), int(h), max(1, int(round(a / med)))))
    elif vis.sum() > 2000:                                                              # visible modules and no box at all
        hl.append((0, 0, vis.shape[1], vis.shape[0], 1))
    ratio = np.ones(len(B))
    if len(B) >= 4:
        cen = np.c_[(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2]
        d = np.linalg.norm(cen[:, None] - cen[None], axis=2)
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, 1)[:, :min(8, len(B) - 1)]
        ratio = area / np.maximum(np.median(area[nn], 1), 1)
    return dict(boxes=len(polys), uncovered=len(hl), missed=sum(h[4] for h in hl), large=int((ratio > 1.6).sum()), small=int((ratio < 0.55).sum()),
                share=float((vis & (cov > 0)).sum() / max(vis.sum(), 1)), visible=float(vis.mean())), hl, ratio


def _test(key):
    cv2.setNumThreads(1)
    img = cv2.imread(os.path.join(ROOT, "data", key))
    polys = [np.array(o["points"], float).reshape(-1, 2) for o in _G["sub"][key]]
    polys = [np.array([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[1, 0], p[1, 1]], [p[0, 0], p[1, 1]]]) if len(p) == 2 else p for p in polys]
    r, hl, ratio = measure(img, polys)
    r.update(key=key, mod=key.split("/")[1], name=os.path.basename(key)[:-4], colour=bool((img.max(2).astype(int) - img.min(2)).mean() > 2))
    from rotation_check import image_tilt
    r["tilt"] = float(image_tilt(img.max(2))[0])
    r["flags"] = r["missed"] + r["large"] + r["small"]
    r["_hl"], r["_ratio"] = hl, ratio.tolist()
    return r


def _draw(r):
    cv2.setNumThreads(1)
    img = cv2.imread(os.path.join(ROOT, "data", r["key"]))
    sc = 2.0 if r["mod"] == "IR" else 1280 / img.shape[1]
    out = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
    polys = [np.array(o["points"], float).reshape(-1, 2) for o in _G["sub"][r["key"]]]
    for p, q in sorted(zip(polys, r["_ratio"]), key=lambda t: t[1]):
        if len(p) == 2:
            p = np.array([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[1, 0], p[1, 1]], [p[0, 0], p[1, 1]]])
        col, th = ((0, 0, 255), 2) if q > 1.6 else ((0, 255, 255), 2) if q < 0.55 else ((255, 220, 0), 1)
        cv2.polylines(out, [np.round(p * sc).astype(np.int32)], True, col, th, cv2.LINE_AA)
    for x, y, w, h, n in r["_hl"]:
        cv2.rectangle(out, (int(x * sc), int(y * sc)), (int((x + w) * sc), int((y + h) * sc)), (255, 0, 255), 3, cv2.LINE_AA)
    os.makedirs(os.path.join(OUT, r["mod"]), exist_ok=True)
    cv2.imwrite(os.path.join(OUT, r["mod"], r["name"] + ".jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 84])


def _train(a):
    cv2.setNumThreads(1)
    key, det, gt = a
    import failure_analysis as fa
    img = cv2.imread(os.path.join(ROOT, "data/train", key.split("/")[0], "image", key.split("/")[1] + ".jpg"))
    boxes = [o["box"] for o in det]
    r, _, _ = measure(img, [np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], float) for b in boxes])
    miss = 0
    for o in gt:
        p = np.array(o["points"])
        gb = (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
        miss += max((fa.box_iou(gb, b) for b in boxes), default=0) < 0.5
    r.update(mod=key.split("/")[0], gt=len(gt), true_missed=int(miss))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v41")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    f = glob.glob(os.path.join(ROOT, "submissions", f"*_{a.version}_*.json"))[0]
    _G["sub"] = json.load(open(f, encoding="utf-8"))
    with Pool(16) as p:
        rows = p.map(_test, sorted(_G["sub"]), chunksize=8)
    # training calibration
    import failure_analysis as fa
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if not k.endswith("#size")}
    raw = fa.load_pred_raw(os.path.join(ROOT, "outputs/analysis/detect"), os.path.join(ROOT, "data/train"))
    det = fa.apply(raw, {"solar_panel": .25, "hotspot": .25, "crack": .25})
    with Pool(16) as p:
        tr = p.map(_train, [(k, det.get(k, []), gt[k]) for k in sorted(gt)], chunksize=8)
    L = [f"# Box check of `{os.path.basename(f)}` [test, no labels] with a calibration on training images", "",
         "Visible, non-black pixels are the modules. 'Missed modules' = visible area outside every outline, in units of the image's median outline. 'Large' = outline above 1.6 x its "
         "neighbours (two modules in one box?). 'Small' = below 0.55 x (a piece of a module?). These are size rules, not labels.", "",
         "## Calibration on the training images (bundled detector's boxes; it was trained on these images)", "",
         "| images | labelled modules | truly missed (no box with IoU ≥ 0.5) | 'missed modules' by the rule | large | small | covered share of the visible area |", "|---|---|---|---|---|---|---|"]
    for mod in ("EO", "IR"):
        R = [r for r in tr if r["mod"] == mod]
        n = sum(r["gt"] for r in R)
        L.append(f"| training {mod} ({len(R)}) | {n:,} | {sum(r['true_missed'] for r in R)} ({sum(r['true_missed'] for r in R) / n:.2%}) | {sum(r['missed'] for r in R)} ({sum(r['missed'] for r in R) / n:.2%}) | "
                 f"{sum(r['large'] for r in R)} ({sum(r['large'] for r in R) / n:.2%}) | {sum(r['small'] for r in R)} ({sum(r['small'] for r in R) / n:.2%}) | {np.mean([r['share'] for r in R]):.3f} |")
    L += ["", "## Test images", "",
          "| images | outlines | 'missed modules' by the rule | images with at least one | large | small | covered share of the visible area: mean / lowest 5% of images | images below 0.90 |", "|---|---|---|---|---|---|---|---|"]
    sub = [("EO, up to 12 modules", lambda r: r["mod"] == "EO" and r["boxes"] <= 12), ("EO, 13 – 40 modules", lambda r: r["mod"] == "EO" and 12 < r["boxes"] <= 40),
           ("EO, more than 40 modules", lambda r: r["mod"] == "EO" and r["boxes"] > 40), ("IR gray", lambda r: r["mod"] == "IR" and not r["colour"]),
           ("IR false colour", lambda r: r["mod"] == "IR" and r["colour"]), ("all", lambda r: True)]
    for name, f_ in sub:
        R = [r for r in rows if f_(r)]
        n = sum(r["boxes"] for r in R)
        sh = np.array([r["share"] for r in R])
        L.append(f"| {name} ({len(R)}) | {n:,} | {sum(r['missed'] for r in R)} ({sum(r['missed'] for r in R) / max(n, 1):.2%}) | {sum(r['missed'] > 0 for r in R)} | {sum(r['large'] for r in R)} ({sum(r['large'] for r in R) / max(n, 1):.2%}) | "
                 f"{sum(r['small'] for r in R)} ({sum(r['small'] for r in R) / max(n, 1):.2%}) | {sh.mean():.3f} / {np.quantile(sh, .05):.3f} | {int((sh < .9).sum())} |")
    tot_b = sum(r["boxes"] for r in rows)
    L += ["", "## Tilted images (module edges not parallel to the image borders)", "",
          "| tilt | images (EO / IR) | outlines | share of all outlines | 'missed modules' | covered share |", "|---|---|---|---|---|---|"]
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 46)):
        R = [r for r in rows if lo <= r["tilt"] < hi]
        L.append(f"| {lo} – {hi if hi < 46 else 45} degrees | {len(R)} ({sum(r['mod'] == 'EO' for r in R)} / {sum(r['mod'] == 'IR' for r in R)}) | {sum(r['boxes'] for r in R):,} | {sum(r['boxes'] for r in R) / tot_b:.2%} | "
                 f"{sum(r['missed'] for r in R)} | {np.mean([r['share'] for r in R]):.3f} |")
    worst = sorted(rows, key=lambda r: (-r["missed"], -(r["tilt"] > 10) * r["tilt"], r["share"]))
    L += ["", "## The 25 images to look at first (most uncovered area, then most tilted)", "", "| image | outlines | missed modules | tilt | covered share |", "|---|---|---|---|---|"]
    for r in worst[:25]:
        L.append(f"| {r['mod']} {r['name']}{' (false colour)' if r['colour'] and r['mod'] == 'IR' else ''} | {r['boxes']} | {r['missed']} | {r['tilt']:.0f} | {r['share']:.3f} |")
    tot = sum(r["boxes"] for r in rows)
    L += ["", f"Images with at least one 'missed module': {sum(r['missed'] > 0 for r in rows)} of {len(rows)}; with 5 or more: {sum(r['missed'] >= 5 for r in rows)}; "
          f"images with no outline at all but visible modules: {sum(r['boxes'] == 0 and r['visible'] > 0.01 for r in rows)}.", ""]
    with open(os.path.join(OUT, "per_image.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "modality", "false_colour", "outlines", "missed_modules", "uncovered_regions", "large", "small", "covered_share", "tilt"])
        for r in rows:
            w.writerow([r["name"], r["mod"], int(r["colour"] and r["mod"] == "IR"), r["boxes"], r["missed"], r["uncovered"], r["large"], r["small"], f"{r['share']:.4f}", f"{r['tilt']:.1f}"])
    first = [r for r in worst if r["missed"] > 0 or r["tilt"] > 10]
    rest = sorted([r for r in rows if not (r["missed"] > 0 or r["tilt"] > 10)], key=lambda r: r["share"])
    show = first + rest[:60]
    with Pool(16) as p:
        p.map(_draw, show, chunksize=4)
    H = ["<!doctype html><meta charset='utf-8'><title>Box check</title><style>body{background:#111;color:#ddd;font:14px sans-serif;margin:12px}a{color:#8cf}img{width:100%;display:block}"
         ".g{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.c{background:#1c1c1c;padding:4px}.c div{padding:2px 0}b.r{color:#f55}b.y{color:#ee4}b.m{color:#f6f}"
         "button{background:#333;color:#ddd;border:1px solid #555;padding:5px 10px;margin:2px;cursor:pointer}button.on{background:#2a5d8a}</style>",
         f"<h2>Box check of {a.version}: the test images with the most flags</h2>",
         "<p>cyan = outline · <b class=m>magenta</b> = visible area that no outline covers (missed module?) · <b class=r>red</b> = large outline (two modules in one?) · "
         "<b class=y>yellow</b> = small outline (a piece?). Size rules, not labels; red and yellow are often false alarms (modules cut by the image border). "
         f"First the {len(first)} images with uncovered area or a tilt above 10 degrees, then the 60 other images with the lowest covered share. Click a picture for full size.</p>",
         "<p>Show: " + "".join(f"<button data-f='{k}'>{t}</button>" for k, t in (("all", "all"), ("m", "with uncovered area"), ("t", "tilted more than 10 degrees"), ("EO", "EO"), ("IR", "IR"), ("fc", "IR false colour"))) + "</p><div class=g>"]
    for r in show:
        cls = " ".join(k for k, v in (("m", r["missed"]), ("t", r["tilt"] > 10), (r["mod"], 1), ("fc", r["colour"] and r["mod"] == "IR")) if v)
        H.append(f"<div class='c {cls}'><a href='{r['mod']}/{r['name']}.jpg' target=_blank><img loading=lazy src='{r['mod']}/{r['name']}.jpg'></a><div>{r['mod']} {r['name']} · outlines {r['boxes']} · "
                 f"<b class=m>missed {r['missed']}</b> · tilt {r['tilt']:.0f}° · <b class=r>large {r['large']}</b> · <b class=y>small {r['small']}</b> · covered {r['share']:.2f}</div></div>")
    H += ["</div><script>document.querySelectorAll('button').forEach(b=>b.onclick=()=>{document.querySelectorAll('button').forEach(x=>x.classList.remove('on'));b.classList.add('on');"
          "const f=b.dataset.f;document.querySelectorAll('.c').forEach(c=>c.style.display=(f=='all'||c.classList.contains(f))?'':'none')})</script>"]
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(H))
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
