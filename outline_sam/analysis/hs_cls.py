"""H2-H4: hotspot crop classifier with invariant inputs, shift augmentation, leave-one-site-out validation.

Inputs per module (from outputs/crops/IR/*.npz, built by analysis/hs_crops.py):
  ch1 crop normalised by its neighbours' brightness (median / MAD of neighbour-median crop)  -> gain/palette cancel
  ch2 crop - neighbour median (same normalisation)                                            -> removes what every module has
  ch3 hot-spot map: max(0, crop - own median) / scale                                         -> hottest part vs own body
  side: hot-spot gap, neighbours' gap, gap difference, hot-region share
Augmentation (same LUT on crop and neighbours): ironbow round-trip with random level/span, gamma, gain/offset;
scale (down to 12-96 px and back); noise; flips.
Folds: hold out G01 / G02 / G03 / G04 (each mostly one hotspot pattern); 'all' trains on everything.
Validation: AUC / AP / best-F1 on held-out GT crops (native, ironbow-shifted, down-scaled), and the official
hotspot F1_TIoU on held-out detector boxes: YOLO's own labels vs classifier relabelling.
Usage (repo root, env AICUP):
  python analysis/hs_cls.py --fold G02            # one fold
  python analysis/hs_cls.py --fold loso           # all four folds
  python analysis/hs_cls.py --fold all --predict-test
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import failure_analysis as fa  # noqa: E402
from tiou import score  # noqa: E402

ROOT = fa.ROOT
CROPS = os.path.join(ROOT, "outputs/crops/IR")
OUT = os.path.join(ROOT, "outputs/hs_cls")
IRON = np.array([[0, 0, 0], [32, 0, 140], [120, 0, 160], [200, 30, 100], [240, 90, 20],
                 [255, 170, 0], [255, 230, 60], [255, 255, 255]], np.float32)


def iron_lut(lo, hi):
    x = np.arange(256, dtype=np.float32)
    idx = np.clip((x - lo) / max(hi - lo, 1) * 255, 0, 255)
    t = np.linspace(0, 255, len(IRON))
    rgb = np.stack([np.interp(idx, t, IRON[:, c]) for c in range(3)], 1)
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


def make_lut(rng, strength=1.0):
    x = np.arange(256, dtype=np.float32)
    if rng.random() < 0.4 * strength:
        x = iron_lut(rng.uniform(0, 90), rng.uniform(170, 255))[x.astype(int)]
    if rng.random() < 0.7 * strength:
        x = 255 * (np.clip(x, 0, 255) / 255) ** rng.uniform(0.6, 1.6)
    if rng.random() < 0.7 * strength:
        x = x * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30)
    return np.clip(x, 0, 255).astype(np.float32)


def features(c, nb, lut=None):
    """c, nb uint8 SxS -> (3,S,S) float32, side (4,)"""
    vis = c > 8
    cf = c.astype(np.float32)
    nf = nb.astype(np.float32)
    if lut is not None:
        cf, nf = lut[c], lut[nb]
    nv = nf[nb > 8] if (nb > 8).sum() > 20 else cf[vis] if vis.sum() > 20 else cf.ravel()
    m = np.median(nv)
    s = np.median(np.abs(nv - m)) * 1.4826 + 2.0
    cv = cf[vis] if vis.sum() > 10 else cf.ravel()
    cm, c99 = np.median(cv), np.percentile(cv, 99)
    nm, n99 = np.median(nv), np.percentile(nv, 99)
    ch1 = np.clip((cf - m) / s, -5, 10)
    ch2 = np.clip((cf - nf) / s, -5, 10)
    ch3 = np.clip((cf - cm) / s, 0, 15)
    x = np.stack([ch1, ch2, ch3]) * vis[None]
    gap, gap_nb = (c99 - cm) / s, (n99 - nm) / s
    share = float(((cf > cm + 0.5 * (c99 - cm)) & vis).sum() / max(vis.sum(), 1))
    side = np.array([gap / 5, gap_nb / 5, (gap - gap_nb) / 5, share * 3], np.float32)
    return x.astype(np.float32), side


def rescale(a, px):
    S = a.shape[0]
    return cv2.resize(cv2.resize(a, (px, px), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_NEAREST)


class DS(Dataset):
    def __init__(self, crop, nb, y, train, shift=None, seed=0):
        self.crop, self.nb, self.y, self.train, self.shift = crop, nb, y, train, shift
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        c, nb = self.crop[i], self.nb[i]
        lut = None
        if self.train:
            r = self.rng
            lut = make_lut(r)
            if r.random() < 0.5:
                px = r.randint(12, 96)
                c, nb = rescale(c, px), rescale(nb, px)
            if r.random() < 0.5:
                c, nb = c[:, ::-1], nb[:, ::-1]
            if r.random() < 0.5:
                c, nb = c[::-1], nb[::-1]
            if r.random() < 0.3:
                n = np.random.default_rng(r.randint(0, 1 << 30)).normal(0, r.uniform(1, 5), c.shape)
                c = np.clip(c + n * (c > 8), 0, 255).astype(np.uint8)
            c, nb = np.ascontiguousarray(c), np.ascontiguousarray(nb)
        elif self.shift == "iron":
            lut = iron_lut(40, 230)
        elif self.shift == "small":
            c, nb = rescale(c, 24), rescale(nb, 24)
        x, side = features(c, nb, lut)
        return torch.from_numpy(x), torch.from_numpy(side), torch.tensor(float(self.y[i]))


class Net(nn.Module):
    def __init__(self, weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1):
        super().__init__()
        m = torchvision.models.resnet18(weights=weights)
        m.fc = nn.Identity()
        self.cnn = m
        self.side = nn.Sequential(nn.Linear(4, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(512 + 32, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x, s):
        x = nn.functional.interpolate(x, size=128, mode="bilinear", align_corners=False)
        return self.head(torch.cat([self.cnn(x), self.side(s)], 1)).squeeze(1)


def load(name):
    z = np.load(os.path.join(CROPS, name + ".npz"))
    return z["crop"], z["nb"], json.loads(str(z["meta"]))


def metrics(y, p):
    o = np.argsort(-p)
    ys = y[o]
    tp = np.cumsum(ys)
    prec, rec = tp / np.arange(1, len(y) + 1), tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    r = p.argsort().argsort() + 1.0
    pos = y.astype(bool)
    auc = (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / max(pos.sum() * (~pos).sum(), 1)
    i = f1.argmax()
    return dict(auc=auc, ap=(prec * ys).sum() / max(y.sum(), 1), f1=f1[i], thr=p[o][i])


@torch.no_grad()
def predict(model, crop, nb, shift=None):
    dl = DataLoader(DS(crop, nb, np.zeros(len(crop)), False, shift), batch_size=512, num_workers=8)
    model.eval()
    out = []
    for x, s, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x.cuda(), s.cuda()).float()).cpu())
    return torch.cat(out).numpy()


def tiou_eval(det_meta, p, gt, keys):
    """Official hotspot F1_TIoU on held-out images: YOLO labels vs classifier relabelling (grid of thresholds)."""
    def build(labels):
        pred = {}
        for m, lab in zip(det_meta, labels):
            if lab is None:
                continue
            b = m["box"]
            pred.setdefault("IR/" + m["stem"], []).append({"label": lab, "points": [[b[0], b[1]], [b[2], b[3]]]})
        return pred
    yolo = [m["yolo"] for m in det_meta]
    base = score(gt, build(yolo), keys)["per_class"]
    rows = [("YOLO", None, None, base["hotspot"], base["solar_panel"])]
    for td in (0.3, 0.5, 0.7):
        for ta in (0.5, 0.7, 0.9):
            lab = []
            for y0, s in zip(yolo, p):
                if y0 == "hotspot" and s < td:
                    lab.append("solar_panel")
                elif y0 == "solar_panel" and s >= ta:
                    lab.append("hotspot")
                else:
                    lab.append(y0)
            r = score(gt, build(lab), keys)["per_class"]
            rows.append(("relabel", td, ta, r["hotspot"], r["solar_panel"]))
    lab = ["hotspot" if s >= 0.5 else "solar_panel" for s in p]  # classifier alone
    r = score(gt, build(lab), keys)["per_class"]
    rows.append(("cls-only@0.5", None, None, r["hotspot"], r["solar_panel"]))
    return rows


def train_fold(fold, args, gt_c, gt_n, gt_m, det_c, det_n, det_m, gt_dict):
    torch.manual_seed(0)
    random.seed(0)
    tr = [i for i, m in enumerate(gt_m) if m["group"] != fold]
    va = [i for i, m in enumerate(gt_m) if m["group"] == fold]
    y = np.array([gt_m[i]["label"] == "hotspot" for i in tr])
    w = np.where(y, 1.0 / max(y.sum(), 1), 3.0 / (~y).sum())
    dl = DataLoader(DS(gt_c[tr], gt_n[tr], y, True, seed=hash(fold) % 1000), batch_size=args.bs,
                    sampler=WeightedRandomSampler(torch.tensor(w), args.steps * args.bs, replacement=True),
                    num_workers=8, drop_last=True, worker_init_fn=lambda i: random.seed(7 + i))
    model = Net().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=args.epochs * args.steps)
    lossf = nn.BCEWithLogitsLoss()
    print(f"\n=== fold {fold}: train {len(tr)} ({int(y.sum())} hotspots), held-out {len(va)} "
          f"({sum(gt_m[i]['label'] == 'hotspot' for i in va)} hotspots) ===", flush=True)
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, s, t in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.cuda(non_blocking=True), s.cuda()).float(), t.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{args.epochs} loss {tot / args.steps:.4f}", flush=True)
    torch.save(model.state_dict(), os.path.join(OUT, f"hs_{fold}.pt"))
    if not va:
        return model, None
    yv = np.array([gt_m[i]["label"] == "hotspot" for i in va])
    res = {}
    for sh in (None, "iron", "small"):
        res[sh or "native"] = metrics(yv, predict(model, gt_c[va], gt_n[va], sh))
    print("held-out GT crops: " + " | ".join(f"{k}: AUC {v['auc']:.3f} AP {v['ap']:.3f} F1 {v['f1']:.3f}" for k, v in res.items()))
    pv = predict(model, gt_c[va], gt_n[va])
    pats = sorted({gt_m[i]["pattern"] for i in va if gt_m[i]["pattern"]})
    for pt in pats:
        pos = [j for j, i in enumerate(va) if gt_m[i]["pattern"] == pt]
        neg = [j for j, i in enumerate(va) if gt_m[i]["label"] != "hotspot"]
        sel = pos + neg
        m = metrics(np.array([1] * len(pos) + [0] * len(neg)), pv[sel])
        print(f"   pattern {pt}: n={len(pos)} AUC {m['auc']:.3f} AP {m['ap']:.3f}")
    di = [i for i, m in enumerate(det_m) if m["group"] == fold]
    pd = predict(model, det_c[di], det_n[di])
    keys = sorted({"IR/" + det_m[i]["stem"] for i in di} | {k for k in gt_dict if k[3:] in {gt_m[i]["stem"] for i in va}})
    rows = tiou_eval([det_m[i] for i in di], pd, gt_dict, keys)
    print("official hotspot TIoU on held-out images (YOLO saw them -> YOLO optimistic):")
    for name, td, ta, h, sp in rows:
        tag = name if td is None else f"relabel drop<{td} add>={ta}"
        print(f"   {tag:26} hotspot F1 {h['F1']:.3f} (R {h['R']:.3f} P {h['P']:.3f} n {h['n_pred']:4})   panel F1 {sp['F1']:.4f}")
    with open(os.path.join(OUT, f"det_scores_{fold}.json"), "w") as f:
        json.dump([{**det_m[i], "score": float(s)} for i, s in zip(di, pd)], f)
    return model, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="loso")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--predict-test", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    gt_c, gt_n, gt_m = load("gt")
    det_c, det_n, det_m = load("det")
    gt_dict = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
    folds = ["G01", "G02", "G03", "G04"] if args.fold == "loso" else [args.fold]
    for f in folds:
        model, _ = train_fold(f, args, gt_c, gt_n, gt_m, det_c, det_n, det_m, gt_dict)
    if args.predict_test:
        te_c, te_n, te_m = load("test")
        p = predict(model, te_c, te_n)
        with open(os.path.join(OUT, "test_scores.json"), "w") as f:
            json.dump([{**m, "score": float(s)} for m, s in zip(te_m, p)], f, ensure_ascii=False)
        col = np.array([m["colour"] for m in te_m])
        hs = np.array([m["label"] == "hotspot" for m in te_m])
        print(f"\ntest: {len(p)} IR boxes. score>=0.5: gray {(p[~col] >= .5).sum()}, colour {(p[col] >= .5).sum()} | "
              f"v4 hotspots: {hs.sum()} (mean score {p[hs].mean():.3f}); v4 panels with score>=0.7: {((p >= .7) & ~hs).sum()}")


if __name__ == "__main__":
    main()
