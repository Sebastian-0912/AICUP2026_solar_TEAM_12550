"""Failure-mode analysis of a detector on labelled TRAIN images, scored with the official F1_TIoU.

Inputs : data/train/{EO,IR}/label/*.json (GT), YOLO txt predictions from analysis/detect_train.sh,
         data/supplement/train_groups.csv
Outputs: printed report + outputs/analysis/report.json + worst-case visualisations in outputs/analysis/vis/

Caveat: the bundled best.pt was trained on ALL train images, so scores here are optimistic
(train-fit). Failure modes that show up even here are real weaknesses; for honest numbers,
retrain the detector on a group split and re-run this script on the held-out groups.

Usage (repo root, env AICUP):
  python analysis/failure_analysis.py [--conf solar_panel=0.25,hotspot=0.25,crack=0.25] [--vis 12]
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiou import CLASSES, score, to_poly  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["crack", "hotspot", "solar_panel"]  # class order of the bundled weights (see yolo2dets.py --names)
ALLOWED = {"EO": {"solar_panel", "crack"}, "IR": {"solar_panel", "hotspot"}}
COLORS = {"solar_panel": (0, 200, 255), "hotspot": (255, 60, 60), "crack": (255, 200, 0)}


def parse_conf(s):
    return {k: float(v) for k, v in (kv.split("=") for kv in s.split(","))}


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def load_gt(train_root):
    gt = {}
    for mod in ("EO", "IR"):
        d = os.path.join(train_root, mod, "label")
        for fn in sorted(os.listdir(d)):
            j = json.load(open(os.path.join(d, fn), encoding="utf-8"))
            key = f"{mod}/{fn[:-5]}"
            gt[key] = [{"label": s["label"], "points": s["points"]} for s in j["shapes"]]
            gt[key + "#size"] = (j["imageWidth"], j["imageHeight"])
    return gt


def load_pred_raw(det_dir, train_root):
    """All candidate boxes (conf >= 0.05) with confidence, before thresholding/post-processing."""
    raw = {}
    for mod in ("EO", "IR"):
        idir = os.path.join(train_root, mod, "image")
        ldir = os.path.join(det_dir, f"train_{mod}", "labels")
        for fn in sorted(os.listdir(idir)):
            stem = os.path.splitext(fn)[0]
            with Image.open(os.path.join(idir, fn)) as im:
                W, H = im.size
            objs = []
            txt = os.path.join(ldir, stem + ".txt")
            if os.path.exists(txt):
                for line in open(txt):
                    v = line.split()
                    lab = NAMES[int(float(v[0]))]
                    c = float(v[5])
                    xc, yc, w, h = map(float, v[1:5])
                    x0, x1 = max(0.0, (xc - w / 2) * W), min(W, (xc + w / 2) * W)
                    y0, y1 = max(0.0, (yc - h / 2) * H), min(H, (yc + h / 2) * H)
                    if x1 - x0 >= 1 and y1 - y0 >= 1:
                        objs.append({"label": lab, "conf": c, "box": (x0, y0, x1, y1)})
            raw[f"{mod}/{stem}"] = objs
    return raw


def apply(raw, conf, rules=True):
    """Same filtering + post-processing as baseline reason/yolo2dets.py."""
    out = {}
    for k, objs in raw.items():
        mod = k.split("/")[0]
        o = [x for x in objs if x["conf"] >= conf.get(x["label"], 0.25)]
        if rules:
            o = [x for x in o if x["label"] in ALLOWED[mod]]
            anom = [x["box"] for x in o if x["label"] != "solar_panel"]
            o = [x for x in o if not (x["label"] == "solar_panel" and any(box_iou(x["box"], a) >= 0.5 for a in anom))]
        out[k] = [{"label": x["label"], "conf": x["conf"], "box": x["box"],
                   "points": [[x["box"][0], x["box"][1]], [x["box"][2], x["box"][3]]]} for x in o]
    return out


def confusion(gt, pred, keys, thr=0.5):
    """Greedy one-to-one matching at IoU >= thr ignoring class; rows = GT class (+background), cols = pred class."""
    labs = list(CLASSES) + ["background"]
    M = {a: Counter() for a in labs}
    for k in keys:
        gs = [(o["label"], to_poly(o["points"])) for o in gt.get(k, [])]
        ps = [(o["label"], to_poly(o["points"])) for o in pred.get(k, [])]
        pairs = []
        for gi, (_, g) in enumerate(gs):
            for pi, (_, p) in enumerate(ps):
                if g is None or p is None or not g.intersects(p):
                    continue
                i = g.intersection(p).area
                iou = i / (g.area + p.area - i)
                if iou >= thr:
                    pairs.append((iou, gi, pi))
        ug, up = set(), set()
        for iou, gi, pi in sorted(pairs, reverse=True):
            if gi in ug or pi in up:
                continue
            ug.add(gi)
            up.add(pi)
            M[gs[gi][0]][ps[pi][0]] += 1
        for gi, (lab, _) in enumerate(gs):
            if gi not in ug:
                M[lab]["background"] += 1
        for pi, (lab, _) in enumerate(ps):
            if pi not in up:
                M["background"][lab] += 1
    return M


def print_confusion(M, title):
    labs = list(CLASSES) + ["background"]
    print(f"\n{title}\n  rows = GT, cols = prediction (IoU>=0.5, class-agnostic greedy match)")
    print("  " + " " * 12 + "".join(f"{c[:11]:>12}" for c in labs))
    for a in labs:
        print("  " + f"{a[:11]:12}" + "".join(f"{(M[a][b] if not (a == b == 'background') else '-'):>12}" for b in labs))


def hotspot_breakdown(gt, pred, res, keys, groups):
    """Classify every hotspot GT and every hotspot prediction into failure modes."""
    gmodes, pmodes = Counter(), Counter()
    per_gt = []
    for k in keys:
        if not k.startswith("IR/"):
            continue
        g_all = [(o["label"], to_poly(o["points"])) for o in gt.get(k, [])]
        p_all = [(o["label"], to_poly(o["points"]), o.get("conf", 1)) for o in pred.get(k, [])]
        det = res["detail"].get((k, "hotspot"))
        hs_g = [g for lab, g in g_all if lab == "hotspot"]
        hs_p = [(p, c) for lab, p, c in p_all if lab == "hotspot"]
        for gi, g in enumerate(hs_g):
            r = det["r"][gi] if det else 0.0
            best_hs = max((g.intersection(p).area / (g.area + p.area - g.intersection(p).area) for p, _ in hs_p if p.intersects(g)), default=0.0)
            best_sp = max((g.intersection(p).area / (g.area + p.area - g.intersection(p).area) for lab, p, _ in p_all if lab == "solar_panel" and p.intersects(g)), default=0.0)
            if best_hs >= 0.5:
                mode = "found (IoU>=0.5)"
            elif best_hs > 0:
                mode = "poor box (0<IoU<0.5)"
            elif best_sp >= 0.5:
                mode = "missed: predicted as solar_panel"
            else:
                mode = "missed: nothing there"
            gmodes[mode] += 1
            per_gt.append({"key": k, "group": groups.get(k.split("/")[1], "?"), "area": g.area, "r": r, "mode": mode})
        for pi, (p, c) in enumerate(hs_p):
            s = det["s"][pi] if det else 0.0
            m = det["match"][pi] if det else -1
            if m < 0:
                on_panel = any(lab == "solar_panel" and g.intersects(p) and g.intersection(p).area / p.area > 0.3 for lab, g in g_all)
                mode = "FP on a normal panel" if on_panel else "FP on background"
            elif s == 0:
                mode = "duplicate of a found hotspot"
            elif s < 0.5:
                mode = "overlaps hotspot but poor box (s<0.5)"
            else:
                mode = "good (s>=0.5)"
            pmodes[mode] += 1
    return gmodes, pmodes, per_gt


def sweep(raw, gt, keys, base_conf, cls, values):
    rows = []
    for t in values:
        conf = dict(base_conf, **{cls: t})
        pred = apply(raw, conf)
        r = score(gt, pred, keys)["per_class"][cls]
        rows.append((t, r["R"], r["P"], r["F1"], r["n_pred"]))
    return rows


def draw(key, gt, pred, train_root, out_path, cls="hotspot"):
    mod, stem = key.split("/")
    im = Image.open(os.path.join(train_root, mod, "image", stem + ".jpg")).convert("RGB")
    d = ImageDraw.Draw(im)
    w = max(2, im.size[0] // 400)
    for o in gt.get(key, []):
        if o["label"] == cls or o["label"] != "solar_panel":
            d.polygon([tuple(p) for p in o["points"]], outline=(0, 255, 0), width=w)  # GT anomaly: green
    for o in pred.get(key, []):
        if o["label"] == cls:
            x0, y0, x1, y1 = o["box"]
            d.rectangle([x0, y0, x1, y1], outline=COLORS[cls], width=w)
            d.text((x0 + 2, y0 + 2), f"{o['conf']:.2f}", fill=COLORS[cls])
    im.save(out_path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--det-dir", default=os.path.join(ROOT, "outputs", "analysis", "detect"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "analysis"))
    ap.add_argument("--conf", default="solar_panel=0.25,hotspot=0.25,crack=0.25")
    ap.add_argument("--vis", type=int, default=12, help="number of worst hotspot images to draw")
    args = ap.parse_args()
    conf = parse_conf(args.conf)
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "supplement", "train_groups.csv")))}

    gt_all = load_gt(args.train_root)
    gt = {k: v for k, v in gt_all.items() if not k.endswith("#size")}
    raw = load_pred_raw(args.det_dir, args.train_root)
    pred = apply(raw, conf)
    keys = sorted(gt)
    report = {"conf": conf}

    print("=" * 70)
    print("Bundled detector on TRAIN images (optimistic: detector was trained on them)")
    print("conf:", conf)
    res = score(gt, pred, keys)
    print(f"\nF1_TIoU = {res['F1_TIoU']:.4f}   (public LB v01: 0.5318; panel 0.889 / hotspot 0.206 / crack 0.500)")
    for c in CLASSES:
        r = res["per_class"][c]
        print(f"  {c:12} F1={r['F1']:.4f}  R={r['R']:.4f}  P={r['P']:.4f}  GT={r['n_gt']:6}  pred={r['n_pred']:6}")
    report["overall"] = res["per_class"]

    # per group
    print("\nPer group (hotspot / crack F1; n GT):")
    report["per_group"] = {}
    for gname in sorted(set(groups.values())):
        gk = [k for k in keys if groups[k.split("/")[1]] == gname]
        r = score(gt, pred, gk)["per_class"]
        report["per_group"][gname] = r
        print(f"  {gname}: panel {r['solar_panel']['F1']:.3f}  hotspot {r['hotspot']['F1']:.3f} (GT {r['hotspot']['n_gt']:3}, pred {r['hotspot']['n_pred']:3})"
              f"  crack {r['crack']['F1']:.3f} (GT {r['crack']['n_gt']:3}, pred {r['crack']['n_pred']:3})")

    M = confusion(gt, pred, keys)
    print_confusion(M, "Confusion matrix (all images)")
    report["confusion"] = {a: dict(M[a]) for a in M}

    gmodes, pmodes, per_gt = hotspot_breakdown(gt, pred, res, keys, groups)
    n = sum(gmodes.values())
    print(f"\nHotspot GT failure modes (n={n}):")
    for m, c in gmodes.most_common():
        print(f"  {m:36} {c:4}  {c / n:.1%}")
    n = sum(pmodes.values())
    print(f"Hotspot prediction failure modes (n={n}):")
    for m, c in pmodes.most_common():
        print(f"  {m:36} {c:4}  {c / n:.1%}")
    report["hotspot_gt_modes"], report["hotspot_pred_modes"] = dict(gmodes), dict(pmodes)

    # hotspot recall by size
    areas = np.array([x["area"] for x in per_gt])
    qs = np.quantile(areas, [0, .25, .5, .75, 1])
    print("\nHotspot recall score r(g) by GT area quartile (px^2):")
    for lo, hi in zip(qs[:-1], qs[1:]):
        sel = [x for x in per_gt if lo <= x["area"] <= hi]
        found = sum(x["mode"].startswith("found") for x in sel)
        print(f"  {lo:8.0f}-{hi:8.0f}: n={len(sel):3}  mean r={np.mean([x['r'] for x in sel]):.3f}  found={found / len(sel):.1%}")

    # threshold sweeps
    vals = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]
    report["sweep"] = {}
    for cls in CLASSES:
        rows = sweep(raw, gt, keys, conf, cls, vals)
        report["sweep"][cls] = rows
        best = max(rows, key=lambda r: r[3])
        print(f"\nThreshold sweep {cls} (others fixed): best conf={best[0]} F1={best[3]:.4f}")
        for t, R, P, F, npred in rows:
            print(f"  conf {t:4.2f}: R={R:.3f} P={P:.3f} F1={F:.3f} pred={npred}")

    # visualise worst hotspot images
    vis_dir = os.path.join(args.out, "vis")
    os.makedirs(vis_dir, exist_ok=True)
    img_loss = defaultdict(float)
    for k in keys:
        if not k.startswith("IR/"):
            continue
        d = res["detail"].get((k, "hotspot"))
        if d:
            img_loss[k] += sum(1 - x for x in d["r"]) + sum(1 - x for x in d["s"])
    worst = sorted(img_loss, key=img_loss.get, reverse=True)[: args.vis]
    for k in worst:
        draw(k, gt, pred, args.train_root, os.path.join(vis_dir, f"hotspot_{k.replace('/', '_')}.jpg"))
    print(f"\nWorst {len(worst)} hotspot images drawn to {vis_dir} (green = GT anomaly, red = predicted hotspot + conf)")
    report["worst_hotspot_images"] = worst

    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
