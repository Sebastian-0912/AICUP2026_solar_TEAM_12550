"""B1 test bench for hotspot scores (plan/11): one score per labelled IR train panel, every site held out.

Rows = the 26,698 labelled IR panels of outputs/crops/IR/gt.npz (true boxes; same order as outputs/emb/IR_gt and the
P0 out-of-fold scores). A score must come from a model that did not see the panel's site.
Metrics (no threshold is chosen on a single held-out site; "pooled" = one threshold for all evaluated sites):
  panel level  AP, AUC, F1 / precision / recall at 0.5, best pooled F1 (upper bound: threshold picked on the pooled labels),
               recall at 5 false alarms per 1,000 normal panels, false alarms per 1,000 normal panels on the hotspot-free
               sites at the pooled threshold that gives recall 0.8, AP per hotspot site
  image level  AUC and AP of "image contains a hotspot" from the image's top score; share of hotspot images whose
               top-scored panel is a hotspot (top-1), whose top 3 contain one (top-3), and all-hotspot recall
               (share of hotspots ranked within the first n panels of their image, n = number of hotspots in the image)
Usage: from dr_bench import load, evaluate, table;  python analysis/dr_bench.py  (prints the frozen baselines)
"""
import collections, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/domain_representation")
SCREEN = ("G02", "G04", "G09")                                     # screening folds, declared before any result
_D = {}


def load():
    """-> dict(crop, nb, meta, y, g, stem, img (image index per row), sites)"""
    if not _D:
        z = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))
        meta = json.loads(str(z["meta"]))
        stem = np.array([m["stem"] for m in meta])
        _, img = np.unique(stem, return_inverse=True)
        _D.update(crop=z["crop"], nb=z["nb"], meta=meta, y=np.array([m["label"] == "hotspot" for m in meta]),
                  g=np.array([m["group"] for m in meta]), stem=stem, img=img, pattern=np.array([m["pattern"] for m in meta]))
        _D["sites"] = sorted(set(_D["g"]))
    return _D


def ap(y, s):
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    return float((np.cumsum(ys) / np.arange(1, len(y) + 1) * ys).sum() / y.sum())


def auc(y, s):
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def evaluate(s, sites=None):
    """s: score per row (NaN = not scored). sites: evaluate only these held-out sites (default: all scored rows)."""
    D = load()
    m = ~np.isnan(s)
    if sites is not None:
        m &= np.isin(D["g"], sites)
    y, sc, g, img = D["y"][m], s[m].astype(np.float64), D["g"][m], D["img"][m]
    r = dict(n=int(m.sum()), pos=int(y.sum()), AP=ap(y, sc), AUC=auc(y, sc))
    pr = sc >= 0.5
    tp, fp, fn = int((pr & y).sum()), int((pr & ~y).sum()), int((~pr & y).sum())
    r.update(F1_05=2 * tp / max(2 * tp + fp + fn, 1), P_05=tp / max(tp + fp, 1), R_05=tp / max(tp + fn, 1), FP_05=fp)
    o = np.argsort(-sc, kind="stable")
    ys = y[o]
    ctp, cfp = np.cumsum(ys), np.cumsum(~ys)
    f1 = 2 * ctp / (ctp + cfp + y.sum())
    r["F1_best"] = float(f1.max())
    nneg = int((~y).sum())
    k = np.searchsorted(cfp, 5 * nneg / 1000, side="right")       # recall with at most 5 false alarms per 1,000 normal panels
    r["R_at_5fp"] = float(ctp[k - 1] / y.sum()) if k > 0 else 0.0
    free = [t for t in sorted(set(g)) if y[g == t].sum() == 0]
    j = np.searchsorted(ctp, 0.8 * y.sum())                       # pooled threshold for recall 0.8
    thr = sc[o][min(j, len(o) - 1)]
    fm = np.isin(g, free)
    r["FPk_free_R80"] = float(1000 * (sc[fm] >= thr).sum() / max(fm.sum(), 1)) if fm.any() else float("nan")
    for t in sorted(set(g)):
        if y[g == t].sum():
            r[f"AP_{t}"] = ap(y[g == t], sc[g == t])
    top, has, t1, t3, hit, tot = [], [], 0, 0, 0, 0
    by = collections.defaultdict(list)
    for i, k_ in enumerate(img):
        by[k_].append(i)
    for ids in by.values():
        ids = np.array(ids)
        oo = ids[np.argsort(-sc[ids], kind="stable")]
        n = int(y[ids].sum())
        top.append(sc[oo[0]])
        has.append(n > 0)
        if n:
            t1 += bool(y[oo[0]])
            t3 += bool(y[oo[:3]].any())
            hit += int(y[oo[:n]].sum())
            tot += n
    has, top = np.array(has), np.array(top)
    r.update(img_AUC=auc(has, top), img_AP=ap(has, top), top1=t1 / max(has.sum(), 1), top3=t3 / max(has.sum(), 1),
             all_recall=hit / max(tot, 1), n_img=len(has), n_img_pos=int(has.sum()))
    return r


COLS = ["AP", "AUC", "F1_05", "P_05", "R_05", "F1_best", "R_at_5fp", "FPk_free_R80", "img_AUC", "img_AP", "top1", "top3", "all_recall"]


def table(rows, cols=COLS, extra=()):
    """rows: [(name, result dict)] -> markdown table"""
    cols = list(cols) + list(extra)
    out = ["| method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, r in rows:
        out.append(f"| {name} | " + " | ".join("–" if c not in r or r[c] != r[c] else (f"{r[c]:.1f}" if c == "FPk_free_R80" else f"{r[c]:.3f}") for c in cols) + " |")
    return "\n".join(out)


def baselines():
    """Frozen P0 out-of-fold scores (12 sites held out in turn): ResNet, DINOv3, hand-made, and combinations."""
    z = np.load(os.path.join(ROOT, "outputs/p0/validation/oof_scores.npz"))
    b = {"ResNet (P0)": z["gt_res"], "DINOv3 linear (P0)": z["gt_dino"], "hand-made gap+strip (P0)": z["gt_dom"]}
    b["max(ResNet, DINOv3)"] = np.maximum(z["gt_res"], z["gt_dino"])
    b["mean of the three"] = (z["gt_res"] + z["gt_dino"] + z["gt_dom"]) / 3
    return {k: v.astype(np.float64) for k, v in b.items()}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    D = load()
    print("rows", len(D["y"]), "hotspots", int(D["y"].sum()), "images", len(set(D["stem"])), "sites", len(D["sites"]))
    B = baselines()
    txt = []
    for name, sites in (("all 12 held-out sites", None), ("screening folds " + " ".join(SCREEN), list(SCREEN))):
        rows = [(k, evaluate(v, sites)) for k, v in B.items()]
        txt += [f"### Baselines, {name}", "", table(rows, extra=[c for c in rows[0][1] if c.startswith("AP_")]), ""]
    print("\n".join(txt))
    open(os.path.join(OUT, "baselines.md"), "w").write("\n".join(txt))
    json.dump({k: evaluate(v) for k, v in B.items()}, open(os.path.join(OUT, "baselines.json"), "w"), indent=1)
