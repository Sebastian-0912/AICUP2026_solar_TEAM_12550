"""P0 validation protocol: every one of the 12 training sites is held out once (earlier: only G01-G04).

Methods (existing implementations, unchanged settings):
  detector          class given by the official detector (bundled best.pt; it was trained on ALL 12 sites -> not held out)
  ResNet            analysis/hs_cls.py, one model per held-out site (outputs/p0/resnet, analysis/p0_resnet_folds.py)
  DINOv3            frozen ViT-L/16 [CLS, mean patch] + logistic regression (analysis/dino_cls.py: fit), gray + false-colour copies
  hand-made         logistic regression on gap_z, strip_z (analysis/hs_domain.py), original + 3 remapped copies
  ensemble          max(ResNet, DINOv3)
  v06 rule          detector class, hotspot -> panel if ensemble < 0.3, panel -> hotspot if ensemble >= 0.9
  combined (v09)    v06 rule OR hand-made >= 0.99
Two evaluations per held-out site:
  classifier-only   label boxes (perfect geometry), classifier decides the class
  end-to-end        detector boxes; the boxes themselves come from a detector that has seen the site
Thresholds: fixed in advance (0.5 for a single classifier; the rule thresholds of v06 / v09), and for the two cheap
models also chosen by an inner leave-one-site-out loop inside the 11 training sites (nested; the held-out site is never used).
For the rules a third variant chooses the thresholds on the other 11 sites' out-of-fold scores (cross-fitted, NOT nested:
those scores come from models whose training data included the held-out site).
Outputs: outputs/p0/validation/{per_site.csv, tables.txt, oof_scores.npz}
Usage (repo root, env AICUP): python analysis/p0_validation.py
"""
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import failure_analysis as fa  # noqa: E402
from dino_cls import fit as dfit, load as dload  # noqa: E402
from hs_domain import ROOT, add_z, extract, make_model  # noqa: E402
from tiou import _score_image, to_poly  # noqa: E402

OUT = os.path.join(ROOT, "outputs/p0/validation")
RES = os.path.join(ROOT, "outputs/p0/resnet")
FEATS = ["gap_z", "strip_c_hi_z"]
AUG = ["aug g0.7", "aug g1.4", "aug mildS"]
GRID = [round(x, 3) for x in list(np.arange(0.05, 0.96, 0.05)) + [0.98, 0.99, 0.995]]


def ap_score(y, p):
    if y.sum() == 0:
        return None
    o = np.argsort(-p, kind="stable")
    ys = y[o]
    return float((np.cumsum(ys) / np.arange(1, len(y) + 1) * ys).sum() / y.sum())


def f1_counts(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    log = []
    P_ = lambda *a: (print(*a, flush=True), log.append(" ".join(str(x) for x in a)))
    # ---------- data ----------
    Fg, Mg = extract("gt", ["orig"] + AUG)
    Fd, Md = extract("det", ["orig"])
    names = add_z(Fg["orig"], Mg)[1]
    cols = [names.index(n) for n in FEATS]
    Xg = {l: add_z(Fg[l], Mg)[0][:, cols] for l in Fg}
    Xd = add_z(Fd["orig"], Md)[0][:, cols]
    y = np.array([m["label"] == "hotspot" for m in Mg])
    g = np.array([m["group"] for m in Mg])
    gd = np.array([m["group"] for m in Md])
    td = np.array([m["label"] for m in Md])                       # label of the best-overlapping label box (IoU >= 0.5) or 'none'
    yd = td == "hotspot"
    yolo = np.array([m["yolo"] for m in Md])
    sites = sorted(set(g))
    Dg, mdg = dload("IR_gt")
    Di, _ = dload("IR_gt_iron")
    Dd, mdd = dload("IR_det")
    assert all(a["stem"] == b["stem"] and a["box"] == b["box"] for a, b in zip(Mg, mdg)) and all(a["stem"] == b["stem"] and a["box"] == b["box"] for a, b in zip(Md, mdd))
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
    img_site = {m["stem"]: m["group"] for m in Mg}
    gt_hot = {k: [to_poly(o["points"]) for o in v if o["label"] == "hotspot"] for k, v in gt.items()}
    gpoly = [None] * len(Mg)                                       # polygon of every label box (same order as Mg: image order, object order)
    ptr = collections.Counter()
    by_stem = collections.defaultdict(list)
    for i, m in enumerate(Mg):
        by_stem[m["stem"]].append(i)
    for stem, ids in by_stem.items():                              # a few tiny label boxes have no crop -> match by bounding box
        key = {}
        for o in gt["IR/" + stem]:
            p = np.array(o["points"], float)
            key[(round(p[:, 0].min(), 2), round(p[:, 1].min(), 2), round(p[:, 0].max(), 2), round(p[:, 1].max(), 2), o["label"])] = o["points"]
        for i in ids:
            b = Mg[i]["box"]
            gpoly[i] = key[(round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2), Mg[i]["label"])]
    # hotspot labels without any detector box (IoU >= 0.5 of the bounding boxes)
    det_by_stem = collections.defaultdict(list)
    for i, m in enumerate(Md):
        det_by_stem[m["stem"]].append(i)
    nobox = collections.Counter()
    for i in np.where(y)[0]:
        b = Mg[i]["box"]
        if max((fa.box_iou(tuple(b), tuple(Md[j]["box"])) for j in det_by_stem[Mg[i]["stem"]]), default=0) < 0.5:
            nobox[g[i]] += 1

    # ---------- out-of-fold scores, all 12 sites ----------
    S_gt = {k: np.zeros(len(Mg), np.float32) for k in ("res", "dino", "dom")}
    S_det = {k: np.zeros(len(Md), np.float32) for k in ("res", "dino", "dom")}
    thr_nested = {"dino": {}, "dom": {}}                           # [mode][site] chosen inside the 11 training sites

    def fit_dino(tr):
        return dfit(np.concatenate([Dg[tr], Di[tr]]), np.concatenate([y[tr], y[tr]]))

    def fit_dom(tr):
        m = make_model("logreg").fit(np.concatenate([Xg[l][tr] for l in ["orig"] + AUG]), np.concatenate([y[tr]] * 4))
        return lambda X: m.predict_proba(X)[:, 1]

    def best_thr(yy, pp):
        best = (-1, 0.5)
        for t in GRID:
            pr = pp >= t
            f = f1_counts(int((pr & yy).sum()), int((pr & ~yy).sum()), int((~pr & yy).sum()))
            if f > best[0]:
                best = (f, t)
        return best[1]

    for s in sites:
        te, ted, tr = g == s, gd == s, g != s
        r = json.load(open(os.path.join(RES, f"gt_scores_{s}.json")))
        assert [x["i"] for x in r] == list(np.where(te)[0])
        S_gt["res"][te] = [x["score"] for x in r]
        r = json.load(open(os.path.join(RES, f"det_scores_{s}.json")))
        assert len(r) == ted.sum() and all(a["stem"] == Md[j]["stem"] and a["box"] == Md[j]["box"] for a, j in zip(r, np.where(ted)[0]))
        S_det["res"][ted] = [x["score"] for x in r]
        for name, fitter, Xgt, Xdt in (("dino", fit_dino, Dg, Dd), ("dom", fit_dom, Xg["orig"], Xd)):
            pred = fitter(tr)
            S_gt[name][te] = pred(Xgt[te])
            S_det[name][ted] = pred(Xdt[ted])
            # nested: inner leave-one-site-out among the 11 training sites
            ig, idt = np.zeros(len(Mg), np.float32), np.zeros(len(Md), np.float32)
            for t in sites:
                if t == s:
                    continue
                ip = fitter(tr & (g != t))
                ig[g == t] = ip(Xgt[g == t])
                idt[gd == t] = ip(Xdt[gd == t])
            thr_nested[name][s] = (best_thr(y[tr], ig[tr]), best_thr(yd[gd != s], idt[gd != s]))
        P_(f"scored held-out {s}: nested thresholds (label boxes / detector boxes) DINOv3 {thr_nested['dino'][s]}, hand-made {thr_nested['dom'][s]}")
    np.savez(os.path.join(OUT, "oof_scores.npz"), **{f"gt_{k}": v for k, v in S_gt.items()}, **{f"det_{k}": v for k, v in S_det.items()})
    json.dump(thr_nested, open(os.path.join(OUT, "nested_thresholds.json"), "w"), indent=1)
    E_gt, E_det = np.maximum(S_gt["res"], S_gt["dino"]), np.maximum(S_det["res"], S_det["dino"])

    def rule(ens, dom, drop, add, dthr):
        lab = np.where((yolo == "hotspot") & (ens < drop), "solar_panel", np.where((yolo == "solar_panel") & (ens >= add), "hotspot", yolo))
        if dthr is not None:
            lab = np.where((lab == "solar_panel") & (dom >= dthr), "hotspot", lab)
        return lab == "hotspot"

    # thresholds for the rules chosen on the OTHER 11 sites (cross-fitted out-of-fold scores, not nested)
    cf = {}
    for s in sites:
        o = gd != s
        best = (-1, None)
        for drop in (0.0, 0.1, 0.3, 0.5):
            for add in (0.5, 0.7, 0.9, 0.95, 0.99, 1.01):
                for dthr in (None, 0.9, 0.95, 0.98, 0.99, 0.995):
                    pr = rule(E_det, S_det["dom"], drop, add, dthr)[o]
                    f = f1_counts(int((pr & yd[o]).sum()), int((pr & ~yd[o]).sum()), int((~pr & yd[o]).sum()) + sum(v for k, v in nobox.items() if k != s))
                    if f > best[0]:
                        best = (f, (drop, add, dthr))
        cf[s] = best[1]
    P_("rule thresholds chosen on the other 11 sites (drop, add, hand-made): " + ", ".join(f"{s} {cf[s]}" for s in sites))

    # ---------- methods ----------
    # classifier-only: boolean prediction per label box, optional score for AP
    def per_site_thr(score, key, j):
        out = np.zeros(len(score), bool)
        for s in sites:
            m = (g if j == 0 else gd) == s
            out[m] = score[m] >= thr_nested[key][s][j]
        return out
    C = collections.OrderedDict()
    C["ResNet >= 0.5"] = (S_gt["res"] >= .5, S_gt["res"])
    C["DINOv3 >= 0.5"] = (S_gt["dino"] >= .5, S_gt["dino"])
    C["DINOv3, nested threshold"] = (per_site_thr(S_gt["dino"], "dino", 0), S_gt["dino"])
    C["ensemble max >= 0.5"] = (E_gt >= .5, E_gt)
    C["ensemble max >= 0.9"] = (E_gt >= .9, E_gt)
    C["hand-made >= 0.5"] = (S_gt["dom"] >= .5, S_gt["dom"])
    C["hand-made >= 0.99"] = (S_gt["dom"] >= .99, S_gt["dom"])
    C["hand-made, nested threshold"] = (per_site_thr(S_gt["dom"], "dom", 0), S_gt["dom"])
    C["combined: max >= 0.9 OR hand-made >= 0.99"] = ((E_gt >= .9) | (S_gt["dom"] >= .99), None)
    E = collections.OrderedDict()
    E["detector"] = (yolo == "hotspot", None)
    E["ResNet >= 0.5"] = (S_det["res"] >= .5, S_det["res"])
    E["DINOv3 >= 0.5"] = (S_det["dino"] >= .5, S_det["dino"])
    E["DINOv3, nested threshold"] = (per_site_thr(S_det["dino"], "dino", 1), S_det["dino"])
    E["ensemble max >= 0.5"] = (E_det >= .5, E_det)
    E["v06 rule (drop < 0.3, add >= 0.9)"] = (rule(E_det, S_det["dom"], .3, .9, None), None)
    E["hand-made >= 0.5"] = (S_det["dom"] >= .5, S_det["dom"])
    E["hand-made >= 0.99"] = (S_det["dom"] >= .99, S_det["dom"])
    E["hand-made, nested threshold"] = (per_site_thr(S_det["dom"], "dom", 1), S_det["dom"])
    E["combined v09 (v06 rule OR hand-made >= 0.99)"] = (rule(E_det, S_det["dom"], .3, .9, .99), None)
    cfp = np.zeros(len(Md), bool)
    for s in sites:
        cfp[gd == s] = rule(E_det, S_det["dom"], *cf[s])[gd == s]
    E["combined, thresholds from the other 11 sites"] = (cfp, None)

    # ---------- evaluation ----------
    stems_of = collections.defaultdict(list)
    for stem, s in img_site.items():
        stems_of[s].append(stem)
    n_img = {s: len(stems_of[s]) for s in sites}

    def official(site_stems, pred_polys_by_stem):
        """hotspot class only: sums for R, P over the given images"""
        sr = sp = 0.0
        ng = npred = 0
        for stem in site_stems:
            gs, ps = gt_hot["IR/" + stem], [to_poly(p) for p in pred_polys_by_stem.get(stem, [])]
            if not gs and not ps:
                continue
            r, s_, _ = _score_image(gs, ps)
            sr += sum(r); sp += sum(s_); ng += len(gs); npred += len(ps)
        return sr, sp, ng, npred

    def fin(sr, sp, ng, npred):
        if ng == 0 and npred == 0:
            return None
        R, P = (sr / ng if ng else 0.0), (sp / npred if npred else 0.0)
        return 2 * R * P / (R + P) if R + P > 0 else 0.0

    rows = []
    fmt = lambda v, d=3: "  n/a" if v is None else f"{v:.{d}f}"
    for mode, methods, grp, truth_hot, truth_norm, meta, polys in (
            ("classifier-only (label boxes)", C, g, y, ~y, Mg, lambda i: gpoly[i]),
            ("end-to-end (detector boxes)", E, gd, yd, td == "solar_panel", Md, lambda i: [[Md[i]["box"][0], Md[i]["box"][1]], [Md[i]["box"][2], Md[i]["box"][3]]])):
        P_(f"\n################ {mode} ################")
        for name, (pred, sc) in methods.items():
            tot = collections.Counter()
            osum = np.zeros(4)
            P_(f"\n--- {name} ---")
            P_("site  images  normal  hotspot     TP     FP     FN      TN   prec  recall     F1      FPR  official     AP  FP/image  FP/1000 normal")
            for s in sites + ["ALL"]:
                if s == "ALL":
                    c, o4 = tot, osum
                    apv = ap_score(truth_hot, sc) if sc is not None else None
                    ni = sum(n_img.values())
                else:
                    m = grp == s
                    extra_fn = nobox[s] if mode.startswith("end") else 0
                    c = collections.Counter(TP=int((pred & truth_hot & m).sum()), FP=int((pred & ~truth_hot & m).sum()), FN=int((~pred & truth_hot & m).sum()) + extra_fn,
                                            TN=int((~pred & truth_norm & m).sum()), FPn=int((pred & truth_norm & m).sum()), normal=int((truth_norm & m).sum()),
                                            hot=int((truth_hot & m).sum()) + extra_fn)
                    pp = collections.defaultdict(list)
                    for i in np.where(m & pred)[0]:
                        pp[meta[i]["stem"]].append(polys(i))
                    o4 = np.array(official(stems_of[s], pp))
                    tot.update(c); osum += o4
                    apv = ap_score(truth_hot[m], sc[m]) if sc is not None else None
                    ni = n_img[s]
                has = c["hot"] > 0
                prec = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else None
                rec = c["TP"] / c["hot"] if has else None
                f1 = f1_counts(c["TP"], c["FP"], c["FN"]) if has else None
                fpr = c["FPn"] / c["normal"] if c["normal"] else None
                off = fin(*o4)
                P_(f"{s:5} {ni:6} {c['normal']:7} {c['hot']:8} {c['TP']:6} {c['FP']:6} {c['FN']:6} {c['TN']:7}  {fmt(prec)}   {fmt(rec)}  {fmt(f1)}  {fmt(fpr, 5)}     {fmt(off)}  {fmt(apv)}   {c['FP'] / ni:7.3f}   {1000 * c['FPn'] / max(c['normal'], 1):8.2f}")
                rows.append([mode, name, s, ni, c["normal"], c["hot"], c["TP"], c["FP"], c["FN"], c["TN"], prec, rec, f1, fpr, off, apv, c["FP"] / ni, 1000 * c["FPn"] / max(c["normal"], 1)])
    with open(os.path.join(OUT, "per_site.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["evaluation", "method", "site", "images", "normal", "hotspots", "TP", "FP", "FN", "TN", "precision", "recall", "F1", "FPR", "official_hotspot_TIoU", "AP", "FP_per_image", "FP_per_1000_normal"])
        w.writerows(rows)
    P_(f"\nhotspot labels without any detector box (IoU >= 0.5): {dict(nobox) or 0}")
    P_(f"detector boxes by (label of the matched label box, detector class): {dict(collections.Counter(zip(td.tolist(), yolo.tolist())))}")
    open(os.path.join(OUT, "tables.txt"), "w").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
