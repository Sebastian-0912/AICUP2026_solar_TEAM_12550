"""Plan 22, step 3: ResNet and E4 trained with the reflection module ("remove + augment").

Same networks, sampler, epochs and seeds as the deployed scores (analysis/p17_resnet.py variant R0d; analysis/dr_train.py experiment E4);
the only differences are the arms:
  A  control: real EO glare removed from the training crops (analysis/rf_mask.py), no painting
  B  A + painted reflections on P_REF of the crops of BOTH classes, label unchanged (analysis/rf_synth.py::augment:
     60% "EO sees it" = painted area removed, 40% "EO misses it" = painted reflection stays)
  C  (E4 only) B + the twin without the reflection goes through the network too; extra loss LAMBDA * (logit - logit of the twin)^2
Arm A draws exactly the random numbers of the original training, so it differs from the stored scores only through the 534 cleaned crops.
Every site is held out in turn; painted crops are made from training-site crops only. After each fit the held-out site is scored
three ways: its real (cleaned) crops; the fixed painted crops of the test bench with the reflection left in; the same with the EO map
removed (outputs/reflect/bench_*.npy). Fold "all": the weights are saved for the test side.
Outputs: outputs/reflect/<model>/<arm>_<fold>_s<seed>.npz (idx, p, b_in, b_cut), outputs/reflect/models/<model>_<arm>_all_s<seed>.pt
Usage (repo root, env AICUP, GPU): python analysis/rf_train.py --model resnet --arm B --fold G02 --seed 0
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rf_synth as RS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/reflect")
P_REF, LAMBDA = 0.3, 0.5
EPOCHS, STEPS, BS = 10, 150, 128


def data():
    z = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))
    meta = json.loads(str(z["meta"]))
    return RS.clean_crops(z["crop"]), z["nb"], np.array([m["label"] == "hotspot" for m in meta]), np.array([m["group"] for m in meta])


def bench(idx):
    return np.load(os.path.join(OUT, "bench_in.npy"), mmap_mode="r")[idx], np.load(os.path.join(OUT, "bench_cut.npy"), mmap_mode="r")[idx]


# ------------------------------------------------------------------ ResNet R0d
def resnet_ds(PR):
    class RDS(PR.DS):
        p_ref = 0.0

        def __getitem__(self, i):
            if self.train and self.p_ref > 0 and self.rng.random() < self.p_ref:
                c, _, _ = RS.augment(self.crop[i], self.nb[i], np.random.default_rng(self.rng.randint(0, 1 << 30)), bool(self.y[i]))
                keep, self.crop = self.crop, {i: c}                                       # the parent reads self.crop[i]
                try:
                    return super().__getitem__(i)
                finally:
                    self.crop = keep
            return super().__getitem__(i)
    return RDS


def run_resnet(arm, fold, seed, dst):
    import p17_resnet as PR
    RDS = resnet_ds(PR)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    crop, nb, Y, G = data()
    tr = np.nonzero(G != fold)[0]
    y = Y[tr]
    w = np.where(y, 1.0 / max(y.sum(), 1), 3.0 / (~y).sum())
    ds = RDS(crop[tr], nb[tr], None, y, "R0d", True, seed=seed)
    ds.p_ref = P_REF if arm != "A" else 0.0
    dl = DataLoader(ds, batch_size=BS, num_workers=6, drop_last=True,
                    sampler=WeightedRandomSampler(torch.tensor(w), STEPS * BS, replacement=True, generator=torch.Generator().manual_seed(seed)), worker_init_fn=PR._winit)
    model = PR.Net(3).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * STEPS)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(EPOCHS):
        model.train()
        for x, s, t in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.cuda(non_blocking=True), s.cuda()).float(), t.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    sc = lambda c, n: PR.predict(model, c, n, None, "R0d", "p").astype(np.float32)
    if fold == "all":
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save(model.state_dict(), os.path.join(OUT, "models", f"resnet_{arm}_all_s{seed}.pt"))
        np.savez(dst, done=1)
    else:
        va = np.nonzero(G == fold)[0]
        bi, bc = bench(va)
        np.savez(dst, idx=va, p=sc(crop[va], nb[va]), b_in=sc(bi, nb[va]), b_cut=sc(bc, nb[va]))


# ------------------------------------------------------------------ E4
class EDS(Dataset):
    """the E4 dataset of analysis/dr_train.py (input 'domain', flips only) with the reflection step after the flips"""

    def __init__(self, crop, nb, y, idx, train, seed=0, p_ref=0.0, twin=False):
        self.c, self.nb, self.y, self.idx, self.train, self.seed, self.p_ref, self.twin, self.cnt = crop, nb, y, idx, train, seed, p_ref, twin, 0

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import dr_train as DT
        i = self.idx[k]
        c, nb, y = self.c[i], self.nb[i], float(self.y[i])
        if not self.train:
            return torch.from_numpy(DT.build_input("domain", c, nb)[0]), torch.tensor(y)
        wi = torch.utils.data.get_worker_info()
        self.cnt += 1
        r = random.Random(hash((self.seed, int(k), wi.id if wi else 0, self.cnt)))
        if r.random() < 0.5:
            c, nb = c[:, ::-1], nb[:, ::-1]
        if r.random() < 0.5:
            c, nb = c[::-1], nb[::-1]
        c, nb = np.ascontiguousarray(c), np.ascontiguousarray(nb)
        pair, c2 = 0.0, c
        if self.p_ref > 0 and r.random() < self.p_ref:
            ca, _, _ = RS.augment(c, nb, np.random.default_rng(r.randint(0, 1 << 30)), bool(y))
            c, pair = ca, 1.0                                                             # view 1 = with the reflection, view 2 = the twin without it
        x = torch.from_numpy(DT.build_input("domain", c, nb)[0])
        x2 = torch.from_numpy(DT.build_input("domain", c2, nb)[0]) if (pair and self.twin) else x
        return x, x2, torch.tensor(y), torch.tensor(pair)


@torch.no_grad()
def e4_predict(model, crop, nb):
    dl = DataLoader(EDS(crop, nb, np.zeros(len(crop)), np.arange(len(crop)), False), batch_size=512, num_workers=8)
    model.eval()
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x.cuda(), None)[0].float()).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def run_e4(arm, fold, seed, dst):
    import dr_train as DT
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    crop, nb, Y, G = data()
    tr = np.nonzero(G != fold)[0]
    twin = arm == "C"
    dl = DataLoader(EDS(crop, nb, Y, tr, True, seed=seed, p_ref=P_REF if arm != "A" else 0.0, twin=twin), batch_size=BS, sampler=DT.StdSampler(Y[tr], STEPS * BS, seed),
                    num_workers=8, drop_last=True, persistent_workers=True)
    model = DT.Net(5, False).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * STEPS)
    for ep in range(EPOCHS):
        model.train()
        for x, x2, yy, pair in dl:
            x, yy, pair = x.cuda(non_blocking=True), yy.cuda(), pair.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(torch.cat([x, x2.cuda(non_blocking=True)]) if twin else x, None)[0]
            lo = lo.float()
            B = len(x)
            if twin:
                loss = (F.binary_cross_entropy_with_logits(lo[:B], yy, reduction="none").sum()
                        + (F.binary_cross_entropy_with_logits(lo[B:], yy, reduction="none") * pair).sum()) / (B + pair.sum())
                loss = loss + LAMBDA * (((lo[:B] - lo[B:]) ** 2) * pair).sum() / pair.sum().clamp(min=1)
            else:
                loss = F.binary_cross_entropy_with_logits(lo, yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    if fold == "all":
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save(model.state_dict(), os.path.join(OUT, "models", f"e4_{arm}_all_s{seed}.pt"))
        np.savez(dst, done=1)
    else:
        va = np.nonzero(G == fold)[0]
        bi, bc = bench(va)
        np.savez(dst, idx=va, p=e4_predict(model, crop[va], nb[va]), b_in=e4_predict(model, bi, nb[va]), b_cut=e4_predict(model, bc, nb[va]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["resnet", "e4"], required=True)
    ap.add_argument("--arm", choices=["A", "B", "C"], required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    d = os.path.join(OUT, a.model)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, f"{a.arm}_{a.fold}_s{a.seed}.npz")
    if os.path.exists(dst):
        return
    t0 = time.time()
    (run_resnet if a.model == "resnet" else run_e4)(a.arm, a.fold, a.seed, dst)
    print(f"DONE {a.model} {a.arm} {a.fold} s{a.seed} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
