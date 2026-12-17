"""Domain-guided hotspot representation: one training run (plan/11, B2.4 / B2.5).

Data: the labelled IR train panels (outputs/crops/IR/gt.npz: 96x96 crop, upright, + median crop of the other panels of the
image). One site is held out; the run saves the scores of the held-out panels (native and after the recovered false-colour
palette remap), the embedding of the held-out panels and the model.
Fixed for every experiment: ResNet-18 (ImageNet start, first layer adapted to the number of input channels), input
up-sampled to 128, classifier head 512->128->1, projection head 512->256->128, AdamW 3e-4 one-cycle, 10 epochs x 150 steps
x batch 128, bfloat16 autocast. Only the factors in EXPS differ.

Factors
  input    raw     [brightness / 255, valid mask]                                     (absolute evidence only)
           legacy  the three channels + 4 side numbers of analysis/hs_cls.py           (reference: existing ResNet input)
           domain  raw + [spot above the local background, spot above a fitted plane, difference to the neighbours'
                   median crop], each in units of the image's noise scale
  sampler  std     25% hotspots, panels drawn as they come (large sites dominate)
           site    25% hotspots with every hotspot site equally likely; 25% normal panels from the same images as those
                   hotspots; 50% normal panels with every site equally likely
  aug      flip    flips only
           full    flips + brightness remaps (gamma, gain, ironbow, recovered test palette) + down-scaling + noise;
                   two views of every panel, classification loss on both
  phys     weight of the auxiliary loss: predict 4 hand-made measurements (gap_z, strip_z, peak_z, hot share) from the image
  fuse     give the same 4 measurements to the classifier as extra inputs
  supcon   weight of the supervised contrastive loss on the two views (xsite: positives must come from another site,
           or be the other view of the same panel)
  cons     weight of the consistency loss 1 - cos(z(view 1), z(view 2))
  synth    share of the normal panels in a batch that are turned into synthetic hotspots (label 1); the untouched twin with
           the same brightness remap is the second view (label 0)
  rank     weight of the ranking loss max(0, 1 - logit(synthetic) + logit(twin))
Usage (repo root, env AICUP): python analysis/dr_train.py --exp E0 --fold G02 --seed 0
"""
import argparse, json, os, random, sys, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, Sampler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr_bench import OUT, ROOT, load
from hs_cls import features as legacy_features, iron_lut, rescale

BASE = dict(input="raw", sampler="std", aug="flip", phys=0.0, fuse=False, supcon=0.0, xsite=False, cons=0.0, synth=0.0, rank=0.0, two_stage=False)
EXPS = {
    "E0": {},                                                      # plain: raw input, standard sampler, flips, BCE
    "E1": dict(sampler="site"),                                    # sampler only
    "E4": dict(input="domain"),                                    # domain maps as input
    "E5": dict(phys=0.5),                                          # physics head
    "E6": dict(fuse=True),                                         # hand-made numbers given to the classifier
    "E7": dict(aug="full"),                                        # augmentation only (two views)
    "E8": dict(aug="full", cons=0.5),                              # + consistency loss
    "E2": dict(aug="full", supcon=0.3),                            # + supervised contrastive loss
    "E3": dict(aug="full", sampler="site", supcon=0.3, xsite=True),  # site sampler + cross-site contrastive loss
    "E1a": dict(aug="full", sampler="site"),                       # control for E3: site sampler + augmentation, no contrastive loss
    "LEG": dict(input="legacy", aug="full"),                       # reference: existing ResNet input and augmentation
    "S2": dict(synth=0.2),                                         # synthetic hotspots, BCE only
    "S3": dict(synth=0.2, rank=0.5),                               # + ranking loss
    "E4S": dict(input="domain", synth=0.2, rank=0.5),              # combinations (only run if the parts help on their own)
    "E4A": dict(input="domain", aug="full"),
    "E4AS": dict(input="domain", aug="full", synth=0.2, rank=0.5),
    "E4AS1": dict(input="domain", aug="full", sampler="site", synth=0.2, rank=0.5),
    "E45AS": dict(input="domain", aug="full", phys=0.5, synth=0.2, rank=0.5),
    "E46": dict(input="domain", fuse=True),                        # round 2: the two parts that helped on their own
    # two stages: (1) the encoder is trained with the contrastive loss ONLY, (2) it is frozen and a classifier is trained on its embedding
    "C2": dict(aug="full", supcon=1.0, two_stage=True),                                   # control: E7 (same views, BCE end to end), E2 (joint)
    "C3": dict(aug="full", sampler="site", supcon=1.0, xsite=True, two_stage=True),       # positives from other sites; control E1a, E3
    "C4": dict(input="domain", aug="full", supcon=1.0, two_stage=True),                   # on the domain-map input; control E4A
}
PHYS = ["gap_z", "strip_c_hi_z", "peak_z", "share"]
_YY, _XX = np.mgrid[0:96, 0:96].astype(np.float32)


def palette_lut():
    """gray level of a train image -> gray level after colouring with the recovered test palette and converting back
    (position along the palette taken as proportional to the gray level: the true spacing is unknown)."""
    lut = np.load(os.path.join(ROOT, "outputs/p0/audit/palette_lut.npy"))            # (256, 3), ordered by luminance
    lum = lut @ np.array([0.299, 0.587, 0.114], np.float32)     # the table is RGB
    lum = np.sort(np.unique(np.round(lum, 2)))
    out = np.interp(np.arange(256) / 255 * (len(lum) - 1), np.arange(len(lum)), lum).astype(np.float32)
    out[:9] = np.arange(9)                                                           # black background stays black
    return out


PAL = palette_lut()


def make_lut(r):
    x = np.arange(256, dtype=np.float32)
    u = r.random()
    if u < 0.2:
        x = PAL[np.clip(x, 0, 255).astype(int)]
    elif u < 0.45:
        x = iron_lut(r.uniform(0, 90), r.uniform(170, 255))[x.astype(int)]
    if r.random() < 0.7:
        x = 255 * (np.clip(x, 0, 255) / 255) ** r.uniform(0.6, 1.6)
    if r.random() < 0.7:
        x = x * r.uniform(0.7, 1.3) + r.uniform(-30, 30)
    x = np.clip(x, 9, 255).astype(np.float32)
    x[:9] = np.arange(9)
    return x


def noise_scale(nb, lut=None):
    v = nb[nb > 8]
    if v.size < 20:
        return 0.0, 4.0
    v = v.astype(np.float32) if lut is None else lut[v]
    m = np.median(v)
    return float(m), float(np.median(np.abs(v - m)) * 1.4826 + 2.0)


def build_input(kind, c, nb, lut=None):
    """c, nb: uint8 96x96 -> (C, 96, 96) float32, side (4,) float32 (zeros unless legacy)"""
    if kind == "legacy":
        return legacy_features(c, nb, lut)
    vis = c > 8
    cf = c.astype(np.float32) if lut is None else lut[c]
    raw = cf / 255 * vis
    if kind == "raw":
        return np.stack([raw, vis.astype(np.float32)]), np.zeros(4, np.float32)
    nf = nb.astype(np.float32) if lut is None else lut[nb]
    _, s = noise_scale(nb, lut)
    vf = vis.astype(np.float32)
    den = cv2.blur(vf, (25, 25))
    bg = cv2.blur(cf * vf, (25, 25)) / np.maximum(den, 1e-3)                         # local background, valid pixels only
    loc = np.clip((cf - bg) / s, 0, 15)
    if vis.sum() > 50:                                                               # plane through the valid pixels
        A = np.stack([_XX[vis], _YY[vis], np.ones(int(vis.sum()), np.float32)], 1)
        co = np.linalg.lstsq(A, cf[vis], rcond=None)[0]
        det = np.clip((cf - (co[0] * _XX + co[1] * _YY + co[2])) / s, 0, 15)
    else:
        det = np.zeros_like(cf)
    nbr = np.clip((cf - nf) / s, -5, 10) * (nb > 8)
    return (np.stack([raw, vf, loc * vf, det * vf, nbr * vf]).astype(np.float32)), np.zeros(4, np.float32)


def synth(c, s, amp, r):
    """Insert a synthetic warm pattern into a normal crop (uint8, upright). amp: peak height in units of the noise scale s.
    Returns None when no visible pattern can be inserted."""
    vis = c > 8
    if vis.sum() < 200:
        return None
    ys, xs = np.nonzero(cv2.erode(vis.astype(np.uint8), np.ones((5, 5), np.uint8)) if vis.sum() > 600 else vis)
    if len(ys) == 0:
        return None
    kind = r.choice(["spot", "spot", "cells", "strip", "region"])
    m = np.zeros((96, 96), np.float32)
    if kind in ("spot", "region"):
        i = r.randrange(len(ys))
        sg = r.uniform(1.2, 4.0) if kind == "spot" else r.uniform(8, 20)
        m = np.exp(-((_XX - xs[i]) ** 2 + (_YY - ys[i]) ** 2) / (2 * sg * sg))
    elif kind == "cells":
        i = r.randrange(len(ys))
        cx, cy = xs[i] // 16, int(ys[i] / 9.6)
        for _ in range(r.randint(1, 6)):
            x0, y0 = cx * 16, int(cy * 9.6)
            m[y0:y0 + 10, x0:x0 + 16] = max(m[y0, x0], r.uniform(0.5, 1.0))
            cx, cy = min(5, max(0, cx + r.choice([-1, 0, 1]))), min(9, max(0, cy + r.choice([-1, 0, 1])))
        m = cv2.GaussianBlur(m, (0, 0), r.uniform(1.0, 2.5))
    else:
        k = r.randrange(3)
        y0 = r.randint(0, 30) if r.random() < 0.4 else 0
        y1 = 96 - (r.randint(0, 30) if r.random() < 0.4 else 0)
        m[y0:y1, 32 * k:32 * k + 32] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), r.uniform(1.5, 3.0))
    if kind in ("strip", "region"):                                                  # broad patterns are faint in real images
        amp = amp * r.uniform(0.15, 0.45)
    base = c.astype(np.float32)
    d = m / max(m.max(), 1e-6) * amp * s * vis
    py, px = np.unravel_index(int(d.argmax()), d.shape)
    room = 250.0 - base[py, px]
    if d[py, px] > room:                                                             # no clipping: shrink the pattern instead
        d = d * max(room, 0.0) / d[py, px]
    if d.max() < 3 * s:                                                              # too faint to be a hotspot: no synthetic sample
        return None
    return np.clip(base + d, 0, 255).astype(np.uint8)


class DS(Dataset):
    def __init__(self, D, idx, cfg, train, tgt, amps=None, seed=0, lut=None):
        self.c, self.nb, self.y, self.idx, self.cfg, self.train, self.tgt, self.amps, self.lut = D["crop"], D["nb"], D["y"], idx, cfg, train, tgt, amps, lut
        self.seed, self.cnt = seed, 0

    def __len__(self):
        return len(self.idx)

    @staticmethod
    def geo(r, full):
        """(down-scale size or None, (noise seed, sigma) or None)"""
        if not full:
            return None, None
        return (r.randint(12, 96) if r.random() < 0.5 else None), ((r.randint(0, 1 << 30), r.uniform(1, 5)) if r.random() < 0.3 else None)

    def view(self, c, nb, g, lut):
        px, nz = g
        if px is not None:
            c, nb = rescale(c, px), rescale(nb, px)
        if nz is not None:
            n = np.random.default_rng(nz[0]).normal(0, nz[1], c.shape)
            c = np.clip(c + n * (c > 8), 0, 255).astype(np.uint8)
        return build_input(self.cfg["input"], np.ascontiguousarray(c), np.ascontiguousarray(nb), lut)

    def __getitem__(self, k):
        i = self.idx[k]
        c, nb, y = self.c[i], self.nb[i], float(self.y[i])
        cfg = self.cfg
        if not self.train:
            x, side = build_input(cfg["input"], c, nb, self.lut)
            return torch.from_numpy(x), torch.from_numpy(side), torch.from_numpy(self.tgt[i]), torch.tensor(y)
        wi = torch.utils.data.get_worker_info()
        self.cnt += 1
        r = random.Random(hash((self.seed, int(k), wi.id if wi else 0, self.cnt)))
        if r.random() < 0.5:
            c, nb = c[:, ::-1], nb[:, ::-1]
        if r.random() < 0.5:
            c, nb = c[::-1], nb[::-1]
        full = cfg["aug"] == "full"
        lut = make_lut(r) if full else None
        pair, y2, c2, tmask = 0.0, y, c, 1.0
        if cfg["synth"] > 0 and y == 0 and r.random() < cfg["synth"] / 0.75:          # 75% of a batch are normal panels
            _, s = noise_scale(nb)
            cs = synth(np.ascontiguousarray(c), s, float(self.amps[r.randrange(len(self.amps))]), r)
            if cs is not None:
                c, pair, y, y2, tmask = cs, 1.0, 1.0, 0.0, 0.0                        # view 2 = the untouched twin
        g1 = self.geo(r, full)
        x, side = self.view(c, nb, g1, lut)
        if pair:                                                                      # twin: same remap, same scale, same noise
            x2, side2 = self.view(c2, nb, g1, lut)
        elif full:
            x2, side2 = self.view(c2, nb, self.geo(r, True), make_lut(r))
        else:
            x2, side2 = x, side
        return (torch.from_numpy(x), torch.from_numpy(side), torch.from_numpy(x2), torch.from_numpy(side2), torch.from_numpy(self.tgt[i]),
                torch.tensor(y), torch.tensor(y2), torch.tensor(pair), torch.tensor(tmask), torch.tensor(int(i)))


class SiteSampler(Sampler):
    def __init__(self, y, g, img, n, seed):
        self.n, self.seed, self.ep = n, seed, 0
        self.pos = {s: np.nonzero(y & (g == s))[0] for s in sorted(set(g[y]))}
        self.neg = {s: np.nonzero(~y & (g == s))[0] for s in sorted(set(g))}
        self.same = {}
        negimg = {}
        for i in np.nonzero(~y)[0]:
            negimg.setdefault(img[i], []).append(i)
        for i in np.nonzero(y)[0]:
            self.same[i] = negimg.get(img[i], [])

    def __len__(self):
        return self.n

    def __iter__(self):
        r = random.Random(self.seed * 1000 + self.ep)
        self.ep += 1
        ps, ns = list(self.pos), list(self.neg)
        out = []
        while len(out) < self.n:
            p = int(r.choice(self.pos[r.choice(ps)]))
            out.append(p)
            out.append(int(r.choice(self.same[p])) if self.same[p] else int(r.choice(self.neg[r.choice(ns)])))
            out += [int(r.choice(self.neg[r.choice(ns)])) for _ in range(2)]
        return iter(out[:self.n])


class StdSampler(Sampler):
    def __init__(self, y, n, seed):
        self.pos, self.neg, self.n, self.seed, self.ep = np.nonzero(y)[0], np.nonzero(~y)[0], n, seed, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        r = np.random.default_rng(self.seed * 1000 + self.ep)
        self.ep += 1
        isp = r.random(self.n) < 0.25
        return iter(np.where(isp, r.choice(self.pos, self.n), r.choice(self.neg, self.n)).tolist())


class Net(nn.Module):
    def __init__(self, cin, side):
        super().__init__()
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        w = m.conv1.weight.data.mean(1, keepdim=True)
        m.conv1 = nn.Conv2d(cin, 64, 7, 2, 3, bias=False)
        m.conv1.weight.data = w.repeat(1, cin, 1, 1) * (3.0 / cin)
        m.fc = nn.Identity()
        self.cnn = m
        self.side = nn.Sequential(nn.Linear(4, 32), nn.ReLU()) if side else None
        self.head = nn.Sequential(nn.Linear(512 + (32 if side else 0), 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.proj = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128))
        self.phys = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, len(PHYS)))

    def forward(self, x, s):
        h = self.cnn(F.interpolate(x, size=128, mode="bilinear", align_corners=False))
        hc = torch.cat([h, self.side(s)], 1) if self.side is not None else h
        return self.head(hc).squeeze(1), F.normalize(self.proj(h).float(), dim=1), self.phys(h), h


def supcon(z, y, site, sid, tau=0.1, xsite=False):
    """z: (2B, d) normalised; y labels; site ids; sid sample ids (the two views of one panel share an id)"""
    sim = z @ z.t() / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None]) & ~eye
    if xsite:
        pos &= (site[:, None] != site[None]) | (sid[:, None] == sid[None])
    logp = sim - torch.logsumexp(sim.masked_fill(eye, -1e9), 1, keepdim=True)
    n = pos.sum(1)
    ok = n > 0
    return -((logp * pos).sum(1)[ok] / n[ok]).mean() if ok.any() else z.sum() * 0


def targets(D):
    from hs_domain import add_z, extract
    Fg, Mg = extract("gt", ["orig"])
    X, names = add_z(Fg["orig"], Mg)
    T = X[:, [names.index(n) for n in PHYS]].astype(np.float32)
    T[:, :3] = np.sign(T[:, :3]) * np.log1p(np.abs(T[:, :3]))                        # compress the heavy tails
    return T


@torch.no_grad()
def predict(model, D, idx, cfg, tgt, lut=None):
    dl = DataLoader(DS(D, idx, cfg, False, tgt, lut=lut), batch_size=512, num_workers=8)
    model.eval()
    P, H = [], []
    for x, s, t, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, _, _, h = model(x.cuda(), (t if cfg["fuse"] else s).cuda())
        P.append(torch.sigmoid(lo.float()).cpu())
        H.append(h.float().cpu())
    return torch.cat(P).numpy(), torch.cat(H).numpy()


@torch.no_grad()
def predict_full(model, D, idx, cfg, tgt, lut=None):
    """-> logit (n,), backbone embedding h (n, 512), normalised projection z (n, 128); rows in the order of idx"""
    dl = DataLoader(DS(D, idx, cfg, False, tgt, lut=lut), batch_size=512, num_workers=8)
    model.eval()
    L, H, Z = [], [], []
    for x, s, t, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, z, _, h = model(x.cuda(), (t if cfg["fuse"] else s).cuda())
        L.append(lo.float().cpu()), H.append(h.float().cpu()), Z.append(z.float().cpu())
    return torch.cat(L).numpy(), torch.cat(H).numpy(), torch.cat(Z).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--fold", required=True, help="held-out site, or 'all'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--test", action="store_true", help="also score the test crops (outputs/crops/IR/test.npz)")
    ap.add_argument("--out-root", default=None, help="write runs/<exp>/ under this folder instead of outputs/domain_representation")
    ap.add_argument("--save-all", action="store_true", help="plan/14: also save the weights and, for ALL bench rows, logit, backbone embedding (512) and "
                    "projection (128); for the held-out rows the same after the palette change -> <tag>_all.npz, <tag>.pt")
    a = ap.parse_args()
    cfg = dict(BASE, **EXPS[a.exp])
    out = os.path.join(a.out_root or OUT, "runs", a.exp)
    os.makedirs(out, exist_ok=True)
    tag = f"{a.fold}_s{a.seed}"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    D = load()
    y, g, img = D["y"], D["g"], D["img"]
    T = targets(D)
    tr = np.nonzero(g != a.fold)[0]
    va = np.nonzero(g == a.fold)[0]
    mu, sd = T[tr].mean(0), T[tr].std(0) + 1e-6                                      # target scaling from the training sites only
    T = (T - mu) / sd
    amps = None
    if cfg["synth"] > 0:                                                             # peak heights of the real training hotspots
        hs = tr[y[tr]]
        v = []
        for i in hs:
            c = D["crop"][i]
            _, s = noise_scale(D["nb"][i])
            cv_ = c[c > 8].astype(np.float32)
            if cv_.size > 50:
                v.append((np.percentile(cv_, 99.5) - np.median(cv_)) / s)
        amps = np.clip(np.array(v), np.percentile(v, 10), np.percentile(v, 90))
    n = a.steps * a.bs
    ytr, gtr = y[tr], g[tr]
    smp = SiteSampler(ytr, gtr, img[tr], n, a.seed) if cfg["sampler"] == "site" else StdSampler(ytr, n, a.seed)
    dl = DataLoader(DS(D, tr, cfg, True, T, amps, seed=a.seed), batch_size=a.bs, sampler=smp, num_workers=8, drop_last=True, persistent_workers=True)
    cin = {"raw": 2, "legacy": 3, "domain": 5}[cfg["input"]]
    model = Net(cin, cfg["input"] == "legacy" or cfg["fuse"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.epochs * a.steps)
    site_id = {s: k for k, s in enumerate(D["sites"])}
    gid = torch.tensor([site_id[s] for s in g])
    two = cfg["aug"] == "full" or cfg["synth"] > 0
    t0 = time.time()
    log = []
    for ep in range(a.epochs):
        model.train()
        tot = dict(bce=0.0, phys=0.0, con=0.0, cons=0.0, rank=0.0)
        for x, s, x2, s2, t, yy, y2, pair, tmask, ii in dl:
            x, s, t, yy, y2, pair, tmask = x.cuda(non_blocking=True), s.cuda(), t.cuda(), yy.cuda(), y2.cuda(), pair.cuda(), tmask.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if two:
                    xa = torch.cat([x, x2.cuda(non_blocking=True)])
                    sa = torch.cat([t, t]) if cfg["fuse"] else torch.cat([s, s2.cuda()])
                    lo, z, ph, _ = model(xa, sa)
                else:
                    lo, z, ph, _ = model(x, t if cfg["fuse"] else s)
            lo, ph = lo.float(), ph.float()
            B = len(x)
            if two:
                w2 = torch.ones_like(pair) if cfg["aug"] == "full" else pair            # twin counts only where it exists
                bce = (F.binary_cross_entropy_with_logits(lo[:B], yy, reduction="none").sum()
                       + (F.binary_cross_entropy_with_logits(lo[B:], y2, reduction="none") * w2).sum()) / (B + w2.sum())
            else:
                bce = F.binary_cross_entropy_with_logits(lo, yy)
            loss = bce * (0.0 if cfg["two_stage"] else 1.0)                           # stage 1 of two_stage: contrastive loss only
            tot["bce"] += bce.item()
            if cfg["phys"] > 0:
                lp = (F.huber_loss(ph[:B], t, reduction="none").mean(1) * tmask).sum() / tmask.sum().clamp(min=1)
                loss = loss + cfg["phys"] * lp
                tot["phys"] += lp.item()
            if cfg["supcon"] > 0:
                si = gid[ii].cuda()
                lc = supcon(z, torch.cat([yy, y2]), torch.cat([si, si]), torch.cat([ii, ii]).cuda(), xsite=cfg["xsite"])
                loss = loss + cfg["supcon"] * lc
                tot["con"] += lc.item()
            if cfg["cons"] > 0:
                keep = pair == 0
                lc = (1 - (z[:B] * z[B:]).sum(1))[keep].mean()
                loss = loss + cfg["cons"] * lc
                tot["cons"] += lc.item()
            if cfg["rank"] > 0 and pair.sum() > 0:
                lr_ = (F.relu(1 - lo[:B] + lo[B:]) * pair).sum() / pair.sum()
                loss = loss + cfg["rank"] * lr_
                tot["rank"] += lr_.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        log.append({k: round(v / a.steps, 4) for k, v in tot.items()})
        print(f"[{a.exp} {tag}] epoch {ep + 1}/{a.epochs} " + " ".join(f"{k} {v}" for k, v in log[-1].items() if v), flush=True)
    if cfg["two_stage"]:                                                            # stage 2: frozen encoder, classifier on its 512-d embedding
        for q in list(model.cnn.parameters()) + list(model.proj.parameters()):
            q.requires_grad_(False)
        model.head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1)).cuda()   # fresh head
        opt2 = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(3):
            model.eval()
            model.head.train()
            tb = 0.0
            for x, s, x2, s2, t, yy, y2, pair, tmask, ii in dl:
                xa, ya = torch.cat([x, x2]).cuda(non_blocking=True), torch.cat([yy, y2]).cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    h = model.cnn(F.interpolate(xa, size=128, mode="bilinear", align_corners=False))
                bce = F.binary_cross_entropy_with_logits(model.head(h.float()).squeeze(1), ya)
                opt2.zero_grad(set_to_none=True)
                bce.backward()
                opt2.step()
                tb += bce.item()
            log.append(dict(stage2_bce=round(tb / a.steps, 4)))
            print(f"[{a.exp} {tag}] stage 2 epoch {ep + 1}/3 bce {log[-1]['stage2_bce']}", flush=True)
    sec = time.time() - t0
    res = dict(exp=a.exp, fold=a.fold, seed=a.seed, cfg=cfg, train_seconds=round(sec, 1), log=log, n_train=int(len(tr)), n_train_pos=int(ytr.sum()))
    if len(va):
        p, h = predict(model, D, va, cfg, T)
        pp, _ = predict(model, D, va, cfg, T, lut=PAL)
        np.savez_compressed(os.path.join(out, tag + ".npz"), idx=va, score=p.astype(np.float32), score_pal=pp.astype(np.float32),
                            **({"h": h.astype(np.float16)} if a.seed == 0 else {}))
    if a.save_all:
        allrows = np.arange(len(y))
        lo, h, z = predict_full(model, D, allrows, cfg, T)
        plo, ph, pz = predict_full(model, D, va, cfg, T, lut=PAL)
        np.savez_compressed(os.path.join(out, tag + "_all.npz"), idx_train=tr, idx_val=va, logit=lo.astype(np.float32), h=h.astype(np.float16),
                            z=z.astype(np.float16), pal_logit=plo.astype(np.float32), pal_h=ph.astype(np.float16), pal_z=pz.astype(np.float16))
        torch.save(model.state_dict(), os.path.join(out, tag + ".pt"))
        res["args"] = vars(a)
    if a.test:
        z = np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))
        Dt = dict(crop=z["crop"], nb=z["nb"], y=np.zeros(len(z["crop"]), bool))
        from hs_domain import add_z, extract
        Ft, Mt = extract("test", ["orig"])
        Xt, names = add_z(Ft["orig"], Mt)
        Tt = Xt[:, [names.index(n_) for n_ in PHYS]].astype(np.float32)
        Tt[:, :3] = np.sign(Tt[:, :3]) * np.log1p(np.abs(Tt[:, :3]))
        Tt = (Tt - mu) / sd
        p, _ = predict(model, Dt, np.arange(len(Dt["y"])), cfg, Tt)
        np.savez_compressed(os.path.join(out, tag + "_test.npz"), score=p.astype(np.float32))
        torch.save(model.state_dict(), os.path.join(out, tag + ".pt"))
    json.dump(res, open(os.path.join(out, tag + ".json"), "w"))
    print(f"[{a.exp} {tag}] done in {sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
