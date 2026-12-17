"""Crack bench, score 1: the ResNet-18 crop classifier of analysis/crack_cls.py, retrained with one site held out at a time.

The original script has two fixed folds. Here every one of the 12 sites is held out once (only G01, G04, G07 have cracks; the other
nine give false alarms on crack-free sites), with several seeds, in PyTorch's deterministic mode. Training recipe unchanged
(crack_cls.Crops: down-scaling 40-200 px, shadow, flips, small rotation, gain).
Held-out crops are scored
  native   as stored (train cracks are close-ups: median 380 px)
  ts       at TEST SCALE: every crop is shrunk to a size drawn once from the module sizes of the test set (never above its own
           size) and enlarged again, so the classifier sees what it sees on test (median 113 px); outputs/crack_bench/ts_px.npy
  ts_flip  mean over the four flips of the ts crop
Outputs: outputs/crack_bench/resnet/<fold>_s<seed>.npz (idx, native, ts, ts_flip)
         --fold all: all-sites model -> outputs/crack_bench/resnet/all_s<seed>.pt and test_s<seed>.npz (p, p_flip) for the 37,302 test boxes
Usage (repo root, env AICUP): python analysis/ck_resnet.py --fold G04 --seed 0
"""
import argparse, csv, os, random, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crack_cls as C

ROOT = C.ROOT
OUT = os.path.join(ROOT, "outputs/crack_bench")
FLIPS = (lambda a: a, lambda a: a[:, ::-1], lambda a: a[::-1], lambda a: a[::-1, ::-1])


def rows_of(split):
    return [r for r in csv.DictReader(open(os.path.join(C.CROPS, "index.csv"))) if r["split"] == split]


def ts_px():
    """test-scale size per train row (fixed once)"""
    p = os.path.join(OUT, "ts_px.npy")
    if not os.path.exists(p):
        os.makedirs(OUT, exist_ok=True)
        tr, te = rows_of("train"), rows_of("test")
        draw = np.random.RandomState(0).choice(np.array([float(r["scale_px"]) for r in te]), len(tr))
        own = np.array([float(r["scale_px"]) for r in tr])
        np.save(p, np.clip(np.minimum(draw, own), 16, 160).round().astype(np.int32))
    return np.load(p)


class View(Dataset):
    """stored crop -> optional shrink-and-enlarge to px -> flip k"""
    def __init__(self, rows, px=None, k=0):
        self.rows, self.px, self.k = rows, px, k

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(os.path.join(C.CROPS, self.rows[i]["path"])), cv2.COLOR_BGR2RGB)
        if self.px is not None and self.px[i] < 160:
            img = C.rescale(img, int(self.px[i]))
        img = np.ascontiguousarray(FLIPS[self.k](img))
        return torch.from_numpy(((img.astype(np.float32) / 255 - C.MEAN) / C.STD).transpose(2, 0, 1))


@torch.no_grad()
def predict(model, rows, px=None, k=0):
    model.eval()
    out = []
    for x in DataLoader(View(rows, px, k), batch_size=256, num_workers=8):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x.cuda(non_blocking=True)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()


def train(rows, seed, epochs=12, steps=150, bs=64):
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    y = np.array([r["label"] == "crack" for r in rows])
    w = np.where(y, 1.0 / y.sum(), 3.0 / (~y).sum())
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(C.Crops(rows, True, seed=seed), batch_size=bs, sampler=WeightedRandomSampler(torch.tensor(w), steps * bs, replacement=True, generator=g), num_workers=8,
                    drop_last=True, worker_init_fn=lambda i: random.seed(1000 * seed + i))
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * steps)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        for x, t in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.cuda(non_blocking=True)).float().squeeze(1), t.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True), ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    d = os.path.join(OUT, "resnet")
    os.makedirs(d, exist_ok=True)
    tr = rows_of("train")
    px = ts_px()
    if a.fold == "all":
        model = train(tr, a.seed)
        torch.save(model.state_dict(), os.path.join(d, f"all_s{a.seed}.pt"))
        te = rows_of("test")
        P = [predict(model, te, None, k) for k in range(4)]
        np.savez_compressed(os.path.join(d, f"test_s{a.seed}.npz"), p=P[0].astype(np.float32), p_flip=np.mean(P, 0).astype(np.float32))
        print(f"all s{a.seed}: test >= 0.5: {int((P[0] >= .5).sum())}, flip mean >= 0.5: {int((np.mean(P, 0) >= .5).sum())}", flush=True)
    else:
        idx = np.array([i for i, r in enumerate(tr) if r["group"] == a.fold])
        model = train([r for r in tr if r["group"] != a.fold], a.seed)
        val = [tr[i] for i in idx]
        nat = predict(model, val)
        T = [predict(model, val, px[idx], k) for k in range(4)]
        np.savez_compressed(os.path.join(d, f"{a.fold}_s{a.seed}.npz"), idx=idx, native=nat.astype(np.float32), ts=T[0].astype(np.float32), ts_flip=np.mean(T, 0).astype(np.float32))
        y = np.array([r["label"] == "crack" for r in val])
        msg = f"{a.fold} s{a.seed}: {len(val)} modules, {int(y.sum())} cracks; >= 0.5 native {int((nat >= .5).sum())}, test scale {int((T[0] >= .5).sum())}"
        if y.any():
            msg += f"; AP native {C.metrics(y, nat)['ap']:.3f}, test scale {C.metrics(y, T[0])['ap']:.3f}, flips {C.metrics(y, np.mean(T, 0))['ap']:.3f}"
        print(msg, flush=True)
