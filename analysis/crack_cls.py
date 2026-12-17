"""C4: crop-level crack classifier (EO modules) with scale augmentation, cross-site validation.

Data: outputs/crops/EO/index.csv (analysis/crack_crops.py). Label = crack vs everything else.
Folds (cross-site): A: val = G01+G07 ; B: val = G04 ; 'all': train on every group (for test inference).
Augmentation: random down-scale to 40-200 px and back (test modules are ~46-197 px), colour jitter,
random dark shadow blobs, flips, small rotation. Balanced sampling.
Reports val ROC-AUC / AP / best-F1 at native scale and with val crops down-scaled to test scale (113 px).
Usage (repo root, env AICUP):
  python analysis/crack_cls.py --fold A
  python analysis/crack_cls.py --fold B
  python analysis/crack_cls.py --fold all --predict-test     # writes outputs/crack_cls/test_scores.csv
"""
import argparse
import csv
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CROPS = os.path.join(ROOT, "outputs/crops/EO")
OUT = os.path.join(ROOT, "outputs/crack_cls")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VAL = {"A": {"G01", "G07"}, "B": {"G04"}, "all": set()}


def rescale(img, px):
    S = img.shape[0]
    return cv2.resize(cv2.resize(img, (px, px), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)


def shadow(img, rng):
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (rng.randint(0, w), rng.randint(0, h)), (rng.randint(w // 6, w // 2), rng.randint(h // 6, h // 2)),
                rng.randint(0, 180), 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), w / 12)
    return (img * (1 - rng.uniform(0.3, 0.7) * m[..., None])).astype(np.uint8)


class Crops(Dataset):
    def __init__(self, rows, train, sim_px=None, seed=0):
        self.rows, self.train, self.sim_px = rows, train, sim_px
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.cvtColor(cv2.imread(os.path.join(CROPS, r["path"])), cv2.COLOR_BGR2RGB)
        if self.sim_px:
            img = rescale(img, self.sim_px)
        if self.train:
            rng = self.rng
            if rng.random() < 0.8:
                img = rescale(img, rng.randint(40, 200))
            if rng.random() < 0.3:
                img = shadow(img, rng)
            if rng.random() < 0.5:
                img = img[:, ::-1]
            if rng.random() < 0.5:
                img = img[::-1]
            img = np.ascontiguousarray(img)
            if rng.random() < 0.5:
                M = cv2.getRotationMatrix2D((80, 80), rng.uniform(-8, 8), 1.0)
                img = cv2.warpAffine(img, M, (160, 160), borderMode=cv2.BORDER_REFLECT)
            a, b = rng.uniform(0.7, 1.3), rng.uniform(-25, 25)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        x = (img.astype(np.float32) / 255 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.tensor(float(r["label"] == "crack"))


def metrics(y, p):
    o = np.argsort(-p)
    y_s = y[o]
    tp = np.cumsum(y_s)
    prec = tp / np.arange(1, len(y) + 1)
    rec = tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    ap = (prec * y_s).sum() / max(y.sum(), 1)
    r = p.argsort().argsort() + 1.0
    pos = y.astype(bool)
    auc = (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
    i = f1.argmax()
    return {"auc": auc, "ap": ap, "f1": f1[i], "thr": p[o][i], "prec": prec[i], "rec": rec[i]}


@torch.no_grad()
def predict(model, rows, sim_px=None, bs=256):
    dl = DataLoader(Crops(rows, False, sim_px), batch_size=bs, num_workers=8)
    out = []
    model.eval()
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x.cuda(non_blocking=True)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="A", choices=list(VAL))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=150, help="batches per epoch")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--predict-test", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(CROPS, "index.csv"))))
    train = [r for r in rows if r["split"] == "train" and r["group"] not in VAL[args.fold]]
    val = [r for r in rows if r["split"] == "train" and r["group"] in VAL[args.fold]]
    y = np.array([r["label"] == "crack" for r in train])
    w = np.where(y, 1.0 / y.sum(), 3.0 / (~y).sum())  # ~1 crack : 3 normal per batch
    sampler = WeightedRandomSampler(torch.tensor(w), args.steps * args.bs, replacement=True)
    dl = DataLoader(Crops(train, True), batch_size=args.bs, sampler=sampler, num_workers=8, drop_last=True,
                    worker_init_fn=lambda i: random.seed(1000 + i + torch.initial_seed() % 1000))
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=args.epochs * args.steps)
    lossf = nn.BCEWithLogitsLoss()
    print(f"fold {args.fold}: train {len(train)} modules ({int(y.sum())} cracks), val {len(val)} "
          f"({sum(r['label'] == 'crack' for r in val)} cracks)", flush=True)
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, t in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.cuda(non_blocking=True)).float().squeeze(1), t.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        msg = f"epoch {ep + 1:2}/{args.epochs} loss {tot / args.steps:.4f}"
        if val and (ep + 1) % 3 == 0:
            yv = np.array([r["label"] == "crack" for r in val])
            for name, sim in (("native", None), ("test-scale 113px", 113)):
                m = metrics(yv, predict(model, val, sim))
                msg += f" | {name}: AUC {m['auc']:.3f} AP {m['ap']:.3f} F1 {m['f1']:.3f} (P {m['prec']:.2f} R {m['rec']:.2f})"
        print(msg, flush=True)
    torch.save(model.state_dict(), os.path.join(OUT, f"resnet18_fold{args.fold}.pt"))
    if val:
        yv = np.array([r["label"] == "crack" for r in val])
        print("\nper val group (test-scale 113px):")
        p = predict(model, val, 113)
        for g in sorted({r["group"] for r in val}):
            idx = [i for i, r in enumerate(val) if r["group"] == g]
            if yv[idx].any():
                m = metrics(yv[idx], p[idx])
                print(f"  {g}: n={len(idx)} cracks={int(yv[idx].sum())} AUC {m['auc']:.3f} AP {m['ap']:.3f} F1 {m['f1']:.3f}")
    if args.predict_test:
        te = [r for r in rows if r["split"] == "test"]
        p = predict(model, te)
        with open(os.path.join(OUT, "test_scores.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["path", "stem", "idx", "v1_label", "score"])
            for r, s in zip(te, p):
                wr.writerow([r["path"], r["stem"], r["idx"], r["label"], f"{s:.5f}"])
        v1c = np.array([r["label"] == "v1_crack" for r in te])
        print(f"\ntest: {len(te)} modules; score>0.5: {(p > .5).sum()}, >0.9: {(p > .9).sum()}; "
              f"v1 crack boxes mean score {p[v1c].mean():.3f} vs v1 panels {p[~v1c].mean():.3f}")


if __name__ == "__main__":
    main()
