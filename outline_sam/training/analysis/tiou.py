"""Local implementation of the official F1_TIoU localization score.

Follows data/evaluation_kit/README.md section 3.1 (points -> polygon) and section 5 (TIoU).
Returns per-class R/P/F1 plus per-GT r(g) and per-prediction s(p) for failure analysis.

gt / pred format: {image_key: [{"label": str, "points": [[x, y], ...]}, ...]}
"""
from collections import defaultdict

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")


def to_poly(points):
    """Kit section 3.1: 2 points = axis-aligned rectangle; >=3 = polygon; invalid -> buffer(0); area 0 -> None."""
    try:
        if len(points) == 2:
            (x0, y0), (x1, y1) = points
            p = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        elif len(points) >= 3:
            p = Polygon(points)
            if not p.is_valid:
                p = p.buffer(0)
        else:
            return None
    except Exception:
        return None
    return p if p.area > 0 else None


def _score_image(gts, preds):
    """gts / preds: lists of shapely polygons (None = invalid) of one class in one image.
    Returns (r list per GT, s list per pred, matched GT index per pred or -1)."""
    r = [0.0] * len(gts)
    s = [0.0] * len(preds)
    best_gt = [-1] * len(preds)
    # 1. recall score per GT: prediction with the largest intersection (first one on ties)
    for gi, g in enumerate(gts):
        if g is None:
            continue
        best, bi = 0.0, -1
        for pi, p in enumerate(preds):
            if p is None:
                continue
            a = g.intersection(p).area
            if a > best:
                best, bi = a, pi
        if bi >= 0:
            p = preds[bi]
            iou = best / (g.area + p.area - best)
            r[gi] = iou * (best / g.area)
    # 2. precision score per prediction
    for pi, p in enumerate(preds):
        if p is None:
            continue
        best, bg = 0.0, -1
        for gi, g in enumerate(gts):
            if g is None:
                continue
            a = g.intersection(p).area
            if a > best:
                best, bg = a, gi
        if bg < 0:
            continue
        g = gts[bg]
        iou = best / (g.area + p.area - best)
        others = [gts[j] for j in range(len(gts)) if j != bg and gts[j] is not None and gts[j].intersects(p)]
        o = 0.0
        if others:
            o = p.intersection(unary_union(others)).difference(g).area / p.area
        s[pi] = iou * (1 - o)
        best_gt[pi] = bg
    # 3. duplicates: keep only the best-scoring prediction per GT (first one on ties)
    keep = {}
    for pi, gi in enumerate(best_gt):
        if gi < 0:
            continue
        if gi not in keep or s[pi] > s[keep[gi]]:
            keep[gi] = pi
    for pi, gi in enumerate(best_gt):
        if gi >= 0 and keep[gi] != pi:
            s[pi] = 0.0
    return r, s, best_gt


def score(gt, pred, keys=None):
    """Compute F1_TIoU over `keys` (default: union of gt and pred keys).

    Returns dict with:
      per_class[c] = {R, P, F1, n_gt, n_pred}
      F1_TIoU
      detail[(key, c)] = {"r": [...], "s": [...], "match": [...]}  (indices follow the order in gt/pred lists
                          filtered to class c)
    """
    keys = sorted(set(gt) | set(pred)) if keys is None else keys
    sums = {c: {"r": 0.0, "s": 0.0, "ng": 0, "np": 0} for c in CLASSES}
    detail = {}
    for k in keys:
        g_by = defaultdict(list)
        p_by = defaultdict(list)
        for o in gt.get(k, []):
            g_by[o["label"]].append(to_poly(o["points"]))
        for o in pred.get(k, []):
            p_by[o["label"]].append(to_poly(o["points"]))
        for c in CLASSES:
            gs, ps = g_by.get(c, []), p_by.get(c, [])
            if not gs and not ps:
                continue
            r, s, m = _score_image(gs, ps)
            sums[c]["r"] += sum(r)
            sums[c]["s"] += sum(s)
            sums[c]["ng"] += len(gs)
            sums[c]["np"] += len(ps)
            detail[(k, c)] = {"r": r, "s": s, "match": m}
    per_class, f1s = {}, []
    for c in CLASSES:
        t = sums[c]
        R = t["r"] / t["ng"] if t["ng"] else 0.0
        P = t["s"] / t["np"] if t["np"] else 0.0
        F1 = 2 * R * P / (R + P) if R + P > 0 else 0.0
        per_class[c] = {"R": R, "P": P, "F1": F1, "n_gt": t["ng"], "n_pred": t["np"]}
        if t["ng"] or t["np"]:
            f1s.append(F1)
    return {"per_class": per_class, "F1_TIoU": sum(f1s) / len(f1s) if f1s else 0.0, "detail": detail}


if __name__ == "__main__":
    # Worked example from kit section 5 ("小算例"): expected R=0.52, P=0.3733, F1=0.4346; +invalid -> F1=0.364
    gt = {"img": [{"label": "crack", "points": [[0, 0], [10, 10]]},
                  {"label": "crack", "points": [[20, 0], [30, 10]]}]}
    preds = [{"label": "crack", "points": [[0, 0], [10, 8]]},
             {"label": "crack", "points": [[0, 0], [10, 5]]},
             {"label": "crack", "points": [[5, 0], [30, 10]]}]
    a = score(gt, {"img": preds})["per_class"]["crack"]
    b = score(gt, {"img": preds + [{"label": "crack", "points": [[0, 0], [1, 1], [2, 2]]}]})["per_class"]["crack"]
    print("R=%.4f P=%.4f F1=%.4f | with invalid F1=%.4f" % (a["R"], a["P"], a["F1"], b["F1"]))
    assert abs(a["F1"] - 0.4346) < 1e-3 and abs(b["F1"] - 0.364) < 1e-3
    print("OK: matches kit worked example")
