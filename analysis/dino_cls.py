"""DINOv3-feature module classifier (frozen ViT-L/16 + linear head), leave-one-site-out validated.

Input per module: f = DINOv3 [CLS ‖ mean patch] (2048) and f − mean(f of the other modules in the same image)
(neighbour context in feature space: what every module of the image shares cancels out).
Head: logistic regression (GPU, class-balanced, weight decay), features standardised on the training fold.
Configs: 'f' (features only), 'f+nb' (with neighbour difference), each trained with the shift-augmented copies
(IR: ironbow/gamma/gain LUT; EO: down-scaled to test scale); 'f+nb noaug' as ablation.
IR folds G01-G04, EO folds G01/G04/G07; reported on held-out originals and held-out shifted copies.
IR also: official hotspot F1_TIoU on held-out detector boxes (YOLO labels vs relabelling).
Final (--predict): train best config on all groups, score test crops -> outputs/dino/<MOD>_test_scores.json
Usage (repo root, env AICUP): python analysis/dino_cls.py [--mod IR|EO|both] [--predict]
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import failure_analysis as fa  # noqa: E402
from hs_cls import metrics, tiou_eval  # noqa: E402

ROOT = fa.ROOT
D = os.path.join(ROOT, "outputs/dino")


def load(name):
    z = np.load(os.path.join(D, name + ".npz"))
    return z["feat"].astype(np.float32), json.loads(str(z["meta"]))


def image_key(m):
    return m.get("key") or m["stem"]


def with_nb(F, meta):
    """[f, f - mean(other modules in same image)]"""
    idx = collections.defaultdict(list)
    for i, m in enumerate(meta):
        idx[image_key(m)].append(i)
    nb = np.empty_like(F)
    for ids in idx.values():
        s = F[ids].sum(0)
        n = len(ids)
        nb[ids] = (s[None] - F[ids]) / (n - 1) if n > 1 else F[ids]
    return np.concatenate([F, F - nb], 1)


def fit(X, y, wd=1e-3, steps=400):
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Xt = torch.from_numpy((X - mu) / sd).cuda()
    yt = torch.from_numpy(y.astype(np.float32)).cuda()
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros(1, device="cuda", requires_grad=True)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6), device="cuda")
    opt = torch.optim.Adam([w, b], lr=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(Xt @ w + b, yt) + wd * (w ** 2).sum()
        loss.backward()
        opt.step()
    W, B = w.detach(), b.detach()

    def predict(Z):
        with torch.no_grad():
            return torch.sigmoid(torch.from_numpy((Z - mu) / sd).cuda() @ W + B).cpu().numpy()
    return predict


def build(mod, cfg):
    if mod == "IR":
        sets = {"orig": load("IR_gt"), "shift": load("IR_gt_iron")}
        anomaly = "hotspot"
    else:
        sets = {"orig": load("EO_train"), "shift": load("EO_train_small")}
        anomaly = "crack"
    out = {}
    for k, (F, meta) in sets.items():
        X = with_nb(F, meta) if "nb" in cfg else F
        out[k] = (X, np.array([m["label"] == anomaly for m in meta]), np.array([m["group"] for m in meta]), meta)
    return out, anomaly


def loso(mod, cfg, aug):
    data, anomaly = build(mod, cfg)
    Xo, y, g, meta = data["orig"]
    Xs = data["shift"][0]
    res = {}
    for hg in sorted(set(g[y])):
        tr, te = g != hg, g == hg
        Xtr, ytr = (np.concatenate([Xo[tr], Xs[tr]]), np.concatenate([y[tr], y[tr]])) if aug else (Xo[tr], y[tr])
        pred = fit(Xtr, ytr)
        res[hg] = {"orig": metrics(y[te], pred(Xo[te])), "shift": metrics(y[te], pred(Xs[te])), "pred": pred}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", default="both")
    ap.add_argument("--predict", action="store_true")
    args = ap.parse_args()
    mods = ["IR", "EO"] if args.mod == "both" else [args.mod]
    ref = {"IR": "ResNet-18 hs_cls LOSO AUC: G01 1.000, G02 0.996, G03 0.857, G04 0.417",
           "EO": "ResNet-18 crack_cls: G04->G01 0.65 / G07 1.00 (fold A), G01+G07->G04 0.879 (113px)"}
    summary = {}
    for mod in mods:
        print(f"\n===== {mod} =====  (reference {ref[mod]})")
        print(f"   {'config':16}" + "".join(f"{'held-out ' + h:>22}" for h in (["G01", "G02", "G03", "G04"] if mod == "IR" else ["G01", "G04", "G07"])) + "   mean AUC orig / shift")
        best = None
        for cfg, aug in (("f", True), ("f+nb", True), ("f+nb", False)):
            r = loso(mod, cfg, aug)
            name = cfg + ("" if aug else " noaug")
            line = f"   {name:16}" + "".join(f"{v['orig']['auc']:>10.3f} / {v['shift']['auc']:.3f}  " for v in r.values())
            mo, ms = np.mean([v["orig"]["auc"] for v in r.values()]), np.mean([v["shift"]["auc"] for v in r.values()])
            print(line + f"   {mo:.3f} / {ms:.3f}", flush=True)
            summary[f"{mod}:{name}"] = {k: {s: {m: float(v[s][m]) for m in ("auc", "ap", "f1")} for s in ("orig", "shift")} for k, v in r.items()}
            score_key = (mo + ms) / 2
            if best is None or score_key > best[0]:
                best = (score_key, cfg, aug, r)
        _, cfg, aug, r = best
        print(f"   best config: {cfg}{'' if aug else ' noaug'}  (AP per site: " + ", ".join(f"{k} {v['orig']['ap']:.3f}" for k, v in r.items()) + ")")
        if mod == "IR":
            Fd, md = load("IR_det")
            Xd = with_nb(Fd, md) if "nb" in cfg else Fd
            gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
            gstem = collections.defaultdict(set)
            for m in md:
                gstem[m["group"]].add(m["stem"])
            print("   official hotspot TIoU on held-out images (YOLO saw them -> optimistic) — best relabel vs YOLO:")
            for hg, v in r.items():
                di = [i for i, m in enumerate(md) if m["group"] == hg]
                rows = tiou_eval([md[i] for i in di], v["pred"](Xd[di]), gt, sorted("IR/" + s for s in gstem[hg]))
                yolo = rows[0][3]["F1"]
                bst = max(rows[1:], key=lambda x: x[3]["F1"])
                tag = bst[0] if bst[1] is None else f"drop<{bst[1]} add>={bst[2]}"
                print(f"     {hg}: YOLO {yolo:.3f} | DINO best {bst[3]['F1']:.3f} ({tag}, n={bst[3]['n_pred']}) | cls-only@0.5 {rows[-1][3]['F1']:.3f}")
        if args.predict:
            data, anomaly = build(mod, cfg)
            Xo, y, g, _ = data["orig"]
            Xtr, ytr = (np.concatenate([Xo, data["shift"][0]]), np.concatenate([y, y])) if aug else (Xo, y)
            pred = fit(Xtr, ytr)
            Ft, mt = load(f"{mod}_test")
            p = pred(with_nb(Ft, mt) if "nb" in cfg else Ft)
            json.dump([{**m, "score": float(s)} for m, s in zip(mt, p)], open(os.path.join(D, f"{mod}_test_scores.json"), "w"), ensure_ascii=False)
            lab = np.array([m["label"] for m in mt])
            if mod == "IR":
                col = np.array([m["colour"] for m in mt])
                hs = lab == "hotspot"
                print(f"   test: v4 hotspots {hs.sum()} (score>=0.5: gray {(hs & ~col & (p >= .5)).sum()}/{(hs & ~col).sum()}, "
                      f"colour {(hs & col & (p >= .5)).sum()}/{(hs & col).sum()}); v4 panels >=0.5: gray {((~hs) & ~col & (p >= .5)).sum()}, "
                      f"colour {((~hs) & col & (p >= .5)).sum()}; >=0.9: gray {((~hs) & ~col & (p >= .9)).sum()}, colour {((~hs) & col & (p >= .9)).sum()}")
            else:
                cr = lab == "v1_crack"
                print(f"   test: v1 cracks {cr.sum()} (score>=0.5: {(cr & (p >= .5)).sum()}); v1 panels >=0.5: {((~cr) & (p >= .5)).sum()}, >=0.9: {((~cr) & (p >= .9)).sum()}")
    json.dump(summary, open(os.path.join(D, "loso_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
