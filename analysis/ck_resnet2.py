"""Crack bench, scores 3 and 4: two variants of the ResNet-18 crack classifier (same protocol and outputs as analysis/ck_resnet.py).

  ts   trained at TEST SCALE: every training crop is shrunk to a size drawn from the module sizes of the test set (never enlarged
       beyond 160) and enlarged again; the base recipe does this for 80% of the crops with sizes 40-200.
  he   every crop is histogram-equalised on its own (luminance, visible pixels only) before training and before scoring: one exposure
       for all modules, bright or dark (teammate's clue of 2026-11-30: histogram equalisation helps the crack class)
  nb   NEIGHBOUR input: the network also sees the median crop of the other modules of the same image (6 channels), with the same
       scaling, flips, rotation and gain applied to both. Idea from the hotspot work: a defect is what differs from the neighbours.
Neighbour crops: outputs/crack_bench/nb_{train,test}.npy (median of up to 30 other modules; a module that is alone gets its own crop).
Outputs: outputs/crack_bench/resnet_<variant>/<fold>_s<seed>.npz, test_s<seed>.npz
Usage (repo root, env AICUP): python analysis/ck_resnet2.py --variant nb --fold G04 --seed 0      (--prep builds the neighbour crops)
"""
import argparse, os, random, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crack_cls as C
from ck_resnet import FLIPS, OUT, rows_of, ts_px

_ROWS = None


def _nb_image(ids):
    rs = np.random.RandomState(len(ids) * 7919 + ids[0])
    cs = np.stack([cv2.cvtColor(cv2.imread(os.path.join(C.CROPS, _ROWS[i]["path"])), cv2.COLOR_BGR2RGB) for i in ids])
    out = np.empty_like(cs)
    for k in range(len(ids)):
        oth = [j for j in range(len(ids)) if j != k]
        if len(oth) > 30:
            oth = list(rs.choice(oth, 30, replace=False))
        out[k] = np.median(cs[oth], 0).astype(np.uint8) if oth else cs[k]
    return ids, out


def prep():
    global _ROWS
    from multiprocessing import Pool
    for split in ("train", "test"):
        p = os.path.join(OUT, f"nb_{split}.npy")
        if os.path.exists(p):
            continue
        _ROWS = rows_of(split)
        by = {}
        for i, r in enumerate(_ROWS):
            by.setdefault(r["stem"], []).append(i)
        A = np.lib.format.open_memmap(p + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(_ROWS), 160, 160, 3))
        with Pool(24) as pool:
            for ids, out in pool.imap_unordered(_nb_image, list(by.values()), chunksize=4):
                A[ids] = out
        A.flush()
        del A
        os.rename(p + ".tmp.npy", p)
        print("neighbour crops", split, len(_ROWS), flush=True)


def equalise(img):
    """histogram equalisation of the luminance of one RGB crop, from its visible pixels only (the black background stays black)"""
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    vis = img.max(2) > 8
    if vis.sum() < 100:
        return img
    h = np.bincount(ycc[..., 0][vis], minlength=256).astype(np.float64)
    cdf = h.cumsum()
    c0 = cdf[cdf > 0][0]
    lut = np.clip(np.rint(255 * (cdf - c0) / max(cdf[-1] - c0, 1)), 0, 255).astype(np.uint8)
    y = ycc[..., 0].copy()
    y[vis] = lut[y[vis]]
    ycc[..., 0] = y
    out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    out[~vis] = img[~vis]
    return out


class Aug(Dataset):
    def __init__(self, rows, ids, variant, train, seed=0, px=None, k=0, split="train"):
        self.rows, self.ids, self.variant, self.train, self.px, self.k = rows, ids, variant, train, px, k
        self.rng = random.Random(seed)
        self.nb = np.load(os.path.join(OUT, f"nb_{split}.npy"), mmap_mode="r") if variant == "nb" else None
        self.sizes = np.array([float(r["scale_px"]) for r in rows_of("test")]) if (train and variant == "ts") else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ims = [cv2.cvtColor(cv2.imread(os.path.join(C.CROPS, r["path"])), cv2.COLOR_BGR2RGB)]
        if self.variant == "he":
            ims[0] = equalise(ims[0])
        if self.nb is not None:
            ims.append(np.array(self.nb[self.ids[i]]))
        if self.train:
            rng = self.rng
            if self.variant == "ts":
                px = int(np.clip(self.sizes[rng.randrange(len(self.sizes))], 16, 200))
                do = True
            else:
                do, px = rng.random() < 0.8, rng.randint(40, 200)
            if do:
                ims = [C.rescale(a, px) for a in ims]
            if rng.random() < 0.3:
                ims[0] = C.shadow(ims[0], rng)
            if rng.random() < 0.5:
                ims = [a[:, ::-1] for a in ims]
            if rng.random() < 0.5:
                ims = [a[::-1] for a in ims]
            ims = [np.ascontiguousarray(a) for a in ims]
            if rng.random() < 0.5:
                M = cv2.getRotationMatrix2D((80, 80), rng.uniform(-8, 8), 1.0)
                ims = [cv2.warpAffine(a, M, (160, 160), borderMode=cv2.BORDER_REFLECT) for a in ims]
            g, b = rng.uniform(0.7, 1.3), rng.uniform(-25, 25)
            ims = [np.clip(a.astype(np.float32) * g + b, 0, 255).astype(np.uint8) for a in ims]
        else:
            if self.px is not None and self.px[i] < 160:
                ims = [C.rescale(a, int(self.px[i])) for a in ims]
            ims = [np.ascontiguousarray(FLIPS[self.k](a)) for a in ims]
        x = np.concatenate([((a.astype(np.float32) / 255 - C.MEAN) / C.STD).transpose(2, 0, 1) for a in ims])
        return torch.from_numpy(x), torch.tensor(float(r["label"] == "crack"))


def make_model(variant):
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    if variant == "nb":
        w = m.conv1.weight.data
        m.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        m.conv1.weight.data = torch.cat([w, w], 1) * 0.5
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m.cuda()


def train(rows, ids, seed, variant, epochs=12, steps=150, bs=64):
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    y = np.array([r["label"] == "crack" for r in rows])
    w = np.where(y, 1.0 / y.sum(), 3.0 / (~y).sum())
    dl = DataLoader(Aug(rows, ids, variant, True, seed), batch_size=bs, num_workers=8, drop_last=True,
                    sampler=WeightedRandomSampler(torch.tensor(w), steps * bs, replacement=True, generator=torch.Generator().manual_seed(seed)),
                    worker_init_fn=lambda i: random.seed(1000 * seed + i))
    model = make_model(variant)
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


@torch.no_grad()
def predict(model, rows, ids, variant, px=None, k=0, split="train"):
    model.eval()
    out = []
    for x, _ in DataLoader(Aug(rows, ids, variant, False, px=px, k=k, split=split), batch_size=256, num_workers=8):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x.cuda(non_blocking=True)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="nb"), ap.add_argument("--fold", default="G04"), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prep", action="store_true")
    a = ap.parse_args()
    if a.prep:
        prep()
        sys.exit()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    d = os.path.join(OUT, "resnet_" + a.variant)
    os.makedirs(d, exist_ok=True)
    tr = rows_of("train")
    px = ts_px()
    if a.fold == "all":
        model = train(tr, np.arange(len(tr)), a.seed, a.variant)
        torch.save(model.state_dict(), os.path.join(d, f"all_s{a.seed}.pt"))
        te = rows_of("test")
        P = [predict(model, te, np.arange(len(te)), a.variant, None, k, "test") for k in range(4)]
        np.savez_compressed(os.path.join(d, f"test_s{a.seed}.npz"), p=P[0].astype(np.float32), p_flip=np.mean(P, 0).astype(np.float32))
        print(f"{a.variant} all s{a.seed}: test >= 0.5: {int((P[0] >= .5).sum())}, flip mean >= 0.5: {int((np.mean(P, 0) >= .5).sum())}", flush=True)
    else:
        idx = np.array([i for i, r in enumerate(tr) if r["group"] == a.fold])
        tid = np.array([i for i, r in enumerate(tr) if r["group"] != a.fold])
        model = train([tr[i] for i in tid], tid, a.seed, a.variant)
        val = [tr[i] for i in idx]
        nat = predict(model, val, idx, a.variant)
        T = [predict(model, val, idx, a.variant, px[idx], k) for k in range(4)]
        np.savez_compressed(os.path.join(d, f"{a.fold}_s{a.seed}.npz"), idx=idx, native=nat.astype(np.float32), ts=T[0].astype(np.float32), ts_flip=np.mean(T, 0).astype(np.float32))
        y = np.array([r["label"] == "crack" for r in val])
        msg = f"{a.variant} {a.fold} s{a.seed}: {len(val)} modules, {int(y.sum())} cracks; >= 0.5 native {int((nat >= .5).sum())}, test scale {int((T[0] >= .5).sum())}"
        if y.any():
            msg += f"; AP native {C.metrics(y, nat)['ap']:.3f}, test scale {C.metrics(y, T[0])['ap']:.3f}, flips {C.metrics(y, np.mean(T, 0))['ap']:.3f}"
        print(msg, flush=True)
