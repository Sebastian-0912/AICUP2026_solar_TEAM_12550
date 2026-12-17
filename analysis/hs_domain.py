"""Hotspot detector from domain knowledge (plan/09): hand-made features per IR module + small model.

Input: rectified module crops and the median crop of their neighbours (outputs/crops/IR/*.npz, 96x96, portrait).
Preparation: gray values squared (gamma 2); every magnitude becomes a robust z-score among the modules of the same image (add_z).
Features (see plan/09):
  G  gap            p99 - median inside the module
  F1 cell peak      max of a cell-sized mean filter - module median
  F2 strip          module cut in 3 strips (both directions): brightest - middle, middle - darkest, flatness, best step
  F3 residual       module - neighbours' median (better of the two 180-degree orientations): peak / p99 / strip of the residual,
                    and how bright the neighbours are at the module's peak position (junction box)
  F4 position       where the peak sits (distance to the short / long edges)
  F5 hot cells      number of hot cells in a 6x10 grid (module and residual), hot-area share
  Exact formulas, parameters and the list of what was / was not tested: doc/experiments_explained_2026-11-26.md, section 8.
Validation: leave one site out (G01..G04): AP / AUC on GT crops, feature-group ablation, remap test (gamma 0.5 / 2 / S-curve applied
to the held-out site), and the official hotspot F1_TIoU on held-out detector boxes. Training rows are augmented with mild remaps.
Usage (repo root, env AICUP):
  python analysis/hs_domain.py              # validation
  python analysis/hs_domain.py --predict    # + train on all sites, score test boxes -> outputs/hs_domain/test_scores.json
"""
import argparse
import collections
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CROPS = os.path.join(ROOT, "outputs/crops/IR")
OUT = os.path.join(ROOT, "outputs/hs_domain")
X01 = np.arange(256) / 255
LUTS = {"orig": None, "gamma 0.5": X01 ** 0.5 * 255, "gamma 2.0": X01 ** 2 * 255, "S-curve": (0.5 - 0.5 * np.cos(np.pi * X01)) * 255,
        "aug g0.7": X01 ** 0.7 * 255, "aug g1.4": X01 ** 1.4 * 255, "aug mildS": (0.6 * X01 + 0.4 * (0.5 - 0.5 * np.cos(np.pi * X01))) * 255}
NAMES = ["gap_raw", "gap", "peak", "strip_c_hi", "strip_c_lo", "strip_c_flat", "step_c", "step_c_pos", "strip_r_hi", "strip_r_lo",
         "step_r", "rpeak", "rp99", "rstrip_c", "rstrip_r", "nb_at_peak", "pos_short", "pos_long", "n_hot", "n_hot_r", "share", "noise"]
MAG = ["gap_raw", "gap", "peak", "strip_c_hi", "strip_c_lo", "strip_c_flat", "step_c", "strip_r_hi", "strip_r_lo", "step_r",
       "rpeak", "rp99", "rstrip_c", "rstrip_r", "nb_at_peak"]          # magnitudes -> z-scored inside each image
FREE = ["step_c_pos", "pos_short", "pos_long", "n_hot", "n_hot_r", "share"]  # scale-free
GROUPS = {"gap only (raw)": ["gap_raw_z"],
          "G  gap (squared)": ["gap_z"],
          "F1 cell peak": ["peak_z"],
          "F2 strips": ["strip_c_hi_z", "strip_c_lo_z", "strip_c_flat_z", "step_c_z", "step_c_pos", "strip_r_hi_z", "strip_r_lo_z", "step_r_z"],
          "F3 residual + F4 position": ["rpeak_z", "rp99_z", "rstrip_c_z", "rstrip_r_z", "nb_at_peak_z", "pos_short", "pos_long"],
          "F5 hot cells": ["n_hot", "n_hot_r", "share"]}
_C = _N = None


def mad(v):
    return float(np.median(np.abs(v - np.median(v))) * 1.4826)


def strips(profile, valid):
    """profile: 96 values across one direction -> (hi, lo, flatness of brightest third, best step size, step position)"""
    if valid.sum() < 48:
        return 0.0, 0.0, 0.0, 0.0, 0.5
    p = np.where(valid, profile, np.nan)
    t = np.array([np.nanmean(p[0:32]), np.nanmean(p[32:64]), np.nanmean(p[64:96])])
    if np.isnan(t).any():
        return 0.0, 0.0, 0.0, 0.0, 0.5
    o = np.sort(t)
    k = int(np.argmax(t))
    flat = float(np.nanstd(p[32 * k:32 * k + 32]))
    best, pos = 0.0, 0.5
    for s in range(16, 81, 4):
        d = abs(np.nanmean(p[:s]) - np.nanmean(p[s:]))
        if d > best:
            best, pos = d, s / 96
    return float(o[2] - o[1]), float(o[1] - o[0]), flat, float(best), float(min(abs(pos - 1 / 3), abs(pos - 2 / 3)))


def feats(args):
    i, lut_name = args
    c0, n0 = _C[i], _N[i]
    lut = LUTS[lut_name]
    V = cv2.erode((c0 > 8).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
    if V.sum() < 300:
        V = c0 > 8
    if V.sum() < 50:
        return np.zeros(len(NAMES), np.float32)
    VN = n0 > 8
    c = c0.astype(np.float32) if lut is None else lut[c0].astype(np.float32)
    gap_raw = np.percentile(c[V], 99) - np.median(c[V])               # reference: plain gap on the (remapped) gray values
    n = n0.astype(np.float32) if lut is None else lut[n0].astype(np.float32)
    c, n = c * c / 255, n * n / 255                                   # squared gray values
    cv_ = c[V]
    cm, p99 = np.median(cv_), np.percentile(cv_, 99)
    nv = n[VN] if VN.sum() > 50 else cv_
    nm = np.median(nv)
    Vf = V.astype(np.float32)

    def mblur(a, k=(16, 10)):
        den = cv2.blur(Vf, k)
        out = cv2.blur(a * Vf, k) / np.maximum(den, 1e-3)
        out[den < 0.6] = -1e3
        return out
    B = mblur(c - cm)
    py, px = np.unravel_index(int(B.argmax()), B.shape)
    peak = B[py, px]
    Bn = cv2.blur((n - nm) * VN, (16, 10))
    r1 = (c - cm) - (n - nm)
    r2 = (c - cm) - (n[::-1, ::-1] - nm)
    r = r1 if np.abs(r1[V]).mean() <= np.abs(r2[V]).mean() else r2
    Br = mblur(r)
    cnt_c, cnt_r = Vf.sum(0), Vf.sum(1)
    pc = ((c - cm) * Vf).sum(0) / np.maximum(cnt_c, 1)               # across the short side -> strips along the long side
    pr = ((c - cm) * Vf).sum(1) / np.maximum(cnt_r, 1)
    sc, sr = strips(pc, cnt_c > 20), strips(pr, cnt_r > 20)
    rsc = strips((r * Vf).sum(0) / np.maximum(cnt_c, 1), cnt_c > 20)
    rsr = strips((r * Vf).sum(1) / np.maximum(cnt_r, 1), cnt_r > 20)
    cells = B[5::10, 8::16]                                           # 10 x 6 cell centres
    cells_r = Br[5::10, 8::16]
    rmax = Br.max()
    out = [gap_raw, p99 - cm, peak, sc[0], sc[1], sc[2], sc[3], sc[4], sr[0], sr[1], sr[3],
           rmax, np.percentile(r[V], 99), rsc[0], rsr[0], Bn[py, px],
           min(py, 95 - py) / 96, min(px, 95 - px) / 96,
           float((cells > 0.5 * peak).sum()) if peak > 0 else 0.0, float((cells_r > 0.5 * rmax).sum()) if rmax > 0 else 0.0,
           float(((c > cm + 0.5 * (p99 - cm)) & V).sum() / V.sum()), mad(cv_)]
    return np.asarray(out, np.float32)


def load(name):
    z = np.load(os.path.join(CROPS, name + ".npz"))
    return z["crop"], z["nb"], json.loads(str(z["meta"]))


def extract(name, lut_names, pool_n=24):
    """-> {lut_name: (N, F) array}, meta ; cached in outputs/hs_domain/feat_<name>.npz"""
    global _C, _N
    path = os.path.join(OUT, f"feat_{name}.npz")
    crops, nb, meta = load(name)
    cache = dict(np.load(path)) if os.path.exists(path) else {}
    todo = [l for l in lut_names if l not in cache]
    if todo:
        _C, _N = crops, nb
        with Pool(pool_n) as p:
            for l in todo:
                cache[l] = np.stack(p.map(feats, [(i, l) for i in range(len(crops))], chunksize=256))
                print(f"   features {name} [{l}] done", flush=True)
        os.makedirs(OUT, exist_ok=True)
        np.savez(path, **cache)
    return {l: cache[l] for l in lut_names}, meta


def add_z(F, meta):
    """-> (X, names): every magnitude as a robust z-score among the modules of the same image, plus the scale-free features.
    Floor of the spread = half the image's typical within-module noise (so uniform images do not explode)."""
    mi = [NAMES.index(c) for c in MAG]
    Z = np.zeros((len(F), len(MAG)), np.float32)
    by = collections.defaultdict(list)
    for i, m in enumerate(meta):
        by[m.get("key") or m["stem"]].append(i)
    noise = F[:, NAMES.index("noise")]
    for ids in by.values():
        a = F[np.ix_(ids, mi)]
        med = np.median(a, 0)
        floor = 0.5 * np.median(noise[ids]) + 0.5
        Z[ids] = (a - med) / (np.median(np.abs(a - med), 0) * 1.4826 + floor)
    Z = np.clip(Z, -20, 60)
    return np.concatenate([Z, F[:, [NAMES.index(c) for c in FREE]]], 1), [c + "_z" for c in MAG] + FREE


def prm(y, p):
    o = np.argsort(-p)
    ys = y[o]
    tp = np.cumsum(ys)
    r = p.argsort().argsort() + 1.0
    return dict(auc=float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1)),
                ap=float((tp / np.arange(1, len(y) + 1) * ys).sum() / max(y.sum(), 1)))


def make_model(kind):
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0,
                                              class_weight="balanced", random_state=0)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    aug = ["aug g0.7", "aug g1.4", "aug mildS"]
    remaps = ["gamma 0.5", "gamma 2.0", "S-curve"]
    Fg, Mg = extract("gt", ["orig"] + aug + remaps)
    Fd, Md = extract("det", ["orig"])
    X = {l: add_z(Fg[l], Mg) for l in Fg}
    names = X["orig"][1]
    X = {l: v[0] for l, v in X.items()}
    Xd = add_z(Fd["orig"], Md)[0]
    y = np.array([m["label"] == "hotspot" for m in Mg])
    g = np.array([m["group"] for m in Mg])
    pat = np.array([m.get("pattern", "") for m in Mg])
    sites = ["G01", "G02", "G03", "G04"]
    col = lambda ns: [names.index(n) for n in ns]

    def loso(cols, kind="logreg", augment=True, eval_luts=("orig",)):
        res = {l: {} for l in eval_luts}
        preds = {l: np.zeros(len(y), np.float32) for l in eval_luts}
        models = {}
        for st in sites:
            tr, te = g != st, g == st
            Xtr = np.concatenate([X[l][tr][:, cols] for l in (["orig"] + aug if augment else ["orig"])])
            ytr = np.concatenate([y[tr]] * (4 if augment else 1))
            m = make_model(kind).fit(Xtr, ytr)
            models[st] = m
            for l in eval_luts:
                preds[l][te] = m.predict_proba(X[l][te][:, cols])[:, 1]
                res[l][st] = prm(y[te], preds[l][te])
        return res, preds, models

    print(f"IR train modules {len(y)}, hotspots {int(y.sum())}; {len(names)} features")
    print("\n[A] single features, no training: AUC / AP over all train modules (z = relative to the other modules of the image)")
    for n_ in ["gap_raw_z", "gap_z", "peak_z", "rpeak_z", "rp99_z", "strip_c_hi_z", "strip_r_hi_z", "rstrip_c_z", "step_c_z", "nb_at_peak_z", "n_hot", "n_hot_r", "share"]:
        r = prm(y, X["orig"][:, names.index(n_)])
        line = f"   {n_:16} AUC {r['auc']:.3f}  AP {r['ap']:.3f}   per pattern AP:"
        for p_ in "ABCD":
            sel = (pat == p_) | ~y
            line += f"  {p_} {prm(y[sel], X['orig'][sel][:, names.index(n_)])['ap']:.3f}"
        print(line)

    print("\n[B] leave-one-site-out, AP per held-out site (logistic regression; training rows augmented with mild remaps)")
    print(f"   {'feature set':38}" + "".join(f"{s:>8}" for s in sites) + f"{'mAP':>8}{'mAUC':>7}")
    cum = []
    rows = [("gap only (raw)", GROUPS["gap only (raw)"])]
    for k in list(GROUPS)[1:]:
        cum = cum + GROUPS[k]
        rows.append(("+ " + k if len(cum) > len(GROUPS[k]) else k, list(cum)))
    for label, ns in rows + [("ALL, gradient boosting", cum)]:
        kind = "gbm" if "boosting" in label else "logreg"
        r = loso(col(ns), kind)[0]["orig"]
        print(f"   {label:38}" + "".join(f"{r[s]['ap']:>8.3f}" for s in sites) + f"{np.mean([r[s]['ap'] for s in sites]):>8.3f}{np.mean([r[s]['auc'] for s in sites]):>7.3f}", flush=True)
    allc = col(cum)

    print("\n[C] remap test: mean AP over held-out sites when the held-out images are remapped (order kept, spacing changed)")
    print(f"   {'model':38}{'orig':>8}" + "".join(f"{l:>11}" for l in remaps))
    for label, cols_, augm in (("gap only (raw), no augmentation", col(GROUPS["gap only (raw)"]), False),
                               ("ALL features, no augmentation", allc, False), ("ALL features, remap augmentation", allc, True)):
        r = loso(cols_, "logreg", augm, ["orig"] + remaps)[0]
        print(f"   {label:38}" + "".join(f"{np.mean([r[l][s]['ap'] for s in sites]):>{8 if l == 'orig' else 11}.3f}" for l in ["orig"] + remaps), flush=True)

    res, preds, models = loso(allc, "logreg", True)
    print("\n[D] per pattern (AP vs normal modules of the held-out site, ALL features):  " +
          "  ".join(f"{p}: {np.mean([prm(y[(g == s) & ((pat == p) | ~y)], preds['orig'][(g == s) & ((pat == p) | ~y)])['ap'] for s in sites if (y & (g == s) & (pat == p)).sum() >= 5]):.3f}"
                    for p in "ABCD"))

    # official metric on held-out detector boxes
    import failure_analysis as fa
    from dino_cls import fit as dfit, load as dload
    from tiou import score
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
    gd = np.array([m["group"] for m in Md])
    Fdg, mdg = dload("IR_gt")
    Fdi, _ = dload("IR_gt_iron")
    Fdd, _ = dload("IR_det")
    yg = np.array([m["label"] == "hotspot" for m in mdg])
    gg = np.array([m["group"] for m in mdg])

    def f1(di, labels):
        pred = collections.defaultdict(list)
        for i, lab in zip(di, labels):
            b = Md[i]["box"]
            pred["IR/" + Md[i]["stem"]].append({"label": lab, "points": [[b[0], b[1]], [b[2], b[3]]]})
        return score(gt, pred, sorted({"IR/" + Md[i]["stem"] for i in di}))["per_class"]["hotspot"]["F1"]

    print("\n[E] official hotspot F1_TIoU on held-out detector boxes, one rule for all sites (G01 / G02 / G03 / G04 -> mean)")
    print("    YOLO was trained on these images (optimistic). ens = v06 rule on max(ResNet, DINOv3): drop < 0.3, add >= 0.9")
    R = collections.defaultdict(list)
    det_scores = np.zeros(len(Md), np.float32)
    for st in sites:
        di = np.where(gd == st)[0]
        p = models[st].predict_proba(Xd[di][:, allc])[:, 1]
        det_scores[di] = p
        yolo = np.array([Md[i]["yolo"] for i in di])
        tr = gg != st
        pe = np.maximum(np.array([r["score"] for r in json.load(open(os.path.join(ROOT, f"outputs/hs_cls/det_scores_{st}.json")))]),
                        dfit(np.concatenate([Fdg[tr], Fdi[tr]]), np.concatenate([yg[tr], yg[tr]]))(Fdd[di]))
        ens = np.where((yolo == "hotspot") & (pe < 0.3), "solar_panel", np.where((yolo == "solar_panel") & (pe >= 0.9), "hotspot", yolo))
        R["YOLO"].append(f1(di, yolo))
        R["ens (v06 rule)"].append(f1(di, ens))
        for t in (0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995):
            R[f"domain only, hotspot if p >= {t}"].append(f1(di, np.where(p >= t, "hotspot", "solar_panel")))
            R[f"ens OR domain >= {t}"].append(f1(di, np.where((ens == "hotspot") | (p >= t), "hotspot", "solar_panel")))
        for t in (0.05, 0.2, 0.5):
            R[f"ens AND domain >= {t}"].append(f1(di, np.where((ens == "hotspot") & (p >= t), "hotspot", "solar_panel")))
    np.save(os.path.join(OUT, "det_scores_loso.npy"), det_scores)
    for k in ["YOLO", "ens (v06 rule)"] + [k for k, _ in sorted(((k, np.mean(v)) for k, v in R.items() if k not in ("YOLO", "ens (v06 rule)")), key=lambda kv: -kv[1])[:8]]:
        print(f"     {k:36} " + " ".join(f"{x:.3f}" for x in R[k]) + f"  -> {np.mean(R[k]):.3f}")

    if args.predict:
        Ft, Mt = extract("test", ["orig"])
        Xt = add_z(Ft["orig"], Mt)[0]
        m = make_model("logreg").fit(np.concatenate([X[l][:, allc] for l in ["orig"] + aug]), np.concatenate([y] * 4))
        p = m.predict_proba(Xt[:, allc])[:, 1]
        json.dump([{"key": a["key"], "idx": a["idx"], "label": a["label"], "colour": a["colour"], "score": float(s)} for a, s in zip(Mt, p)],
                  open(os.path.join(OUT, "test_scores.json"), "w"))
        colr = np.array([a["colour"] for a in Mt])
        print(f"\n[F] test: score>=0.5 gray {(p[~colr] >= .5).sum()} of {(~colr).sum()}, colour {(p[colr] >= .5).sum()} of {colr.sum()}; "
              f">=0.9 gray {(p[~colr] >= .9).sum()}, colour {(p[colr] >= .9).sum()}")
        imp = sorted(zip(np.abs(np.corrcoef(np.c_[Xt[:, allc], p].T)[-1, :-1]), [names[i] for i in allc]), reverse=True)[:8]
        print("   features most correlated with the test score: " + ", ".join(f"{n_} {v:.2f}" for v, n_ in imp))


if __name__ == "__main__":
    main()
