"""plan/17 phase 2: the ResNet hotspot branch retrained on Ironbow colour [training data, every site held out].

The deployed ResNet (analysis/hs_cls.py) does not look at the gray image itself: its three input channels are computed from gray
values (panel against its neighbours' brightness, panel minus neighbour median, hot-spot map) plus four numbers. 'Retraining on colour'
therefore needs a choice of input. Two families, declared before any result:
  plain image (the network sees the panel crop as a picture, ImageNet normalisation, no neighbour information, no side numbers)
    R1   gray crop (three equal channels)
    R2   Ironbow crop (analysis/p17_ironbow.py: whole image coloured with FLIR's palette, JPEG 95, then cropped)
    R3   mixed: every training sample is shown in gray or in Ironbow with probability 1/2
  deployed design (the three computed channels and four numbers of hs_cls.py, with its brightness augmentation), plus three more channels
    R0d  nothing added: the deployed recipe retrained with deterministic launches (control for seeds and determinism)
    R5g  + the gray crop as a picture (control: same network size as R5)
    R5   + the Ironbow crop as a picture
R4 of the plan (BT.601 or inverse round trip) is not trained: in phase 1 these versions are gray to within 0.009 feature distance.
Matched in all variants: ResNet-18 with ImageNet weights, AdamW 3e-4 one-cycle, 10 epochs x 150 steps, batch 128, the 1 : 3 sampling of
hs_cls.py, flips and down-scaling; seeds 0, 1, 2 with deterministic launches. The plain variants get no brightness augmentation and no
noise (phase 3 of the plan is where those belong); the deployed-design variants keep the deployed augmentation on the computed channels.
Declared tests:
  colour helps the trained encoder  = R2 or R3 above R1, or R5 above R5g, in macro AP over the sites with hotspots, with the same sign
                                      in all three seeds.
  it works for the method           = with the variant's 3-seed mean in the place of the ResNet score, the four-score mean
                                      (ResNet + DINOv3 + J + E4) / 4 has a higher AP than BOTH the stored control and the same family's
                                      gray control (R1, or R5g), each with an image-grouped 90% bootstrap interval above 0, and
                                      the transferred F1 does not fall below the stored control's.
Outputs: outputs/ironbow_plan17/resnet/<variant>_<fold>_s<seed>.npz, ironbow_resnet_report.md, resnet_eval.json
Usage (repo root, env AICUP): python analysis/p17_resnet.py --variant R2 --fold G04 --seed 0 | --jobs | --stage eval
"""
import argparse, json, os, random, sys, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hs_cls import features, make_lut, rescale

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P17 = os.path.join(ROOT, "outputs/ironbow_plan17")
OUT = os.path.join(P17, "resnet")
PLAIN, ENG = ("R1", "R2", "R3"), ("R0d", "R5g", "R5")
VARIANTS = ENG + PLAIN
VNAME = {"R0d": "deployed design, retrained", "R5g": "deployed design + gray picture", "R5": "deployed design + Ironbow picture",
         "R1": "plain picture, gray", "R2": "plain picture, Ironbow", "R3": "plain picture, mixed gray / Ironbow"}
VIEWS = {"R0d": ["p"], "R5g": ["p"], "R5": ["p"], "R1": ["gray", "iron"], "R2": ["gray", "iron"], "R3": ["gray", "iron"]}
SEEDS = (0, 1, 2)
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
pic = lambda a: ((np.ascontiguousarray(a).astype(np.float32).transpose(2, 0, 1) / 255) - MEAN) / STD
gray3 = lambda c: np.repeat(c[:, :, None], 3, 2)


class DS(Dataset):
    """crop, nb: gray uint8 (N, 96, 96); col: RGB uint8 (N, 96, 96, 3) or None; view (scoring only): 'gray' | 'iron' | 'p'"""

    def __init__(self, crop, nb, col, y, variant, train, seed=0, view="p"):
        self.crop, self.nb, self.col, self.y, self.v, self.train, self.view, self.seed = crop, nb, col, y, variant, train, view, seed
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        v, r = self.v, self.rng
        c, nb = self.crop[i], self.nb[i]
        if self.train:
            need_col = v in ("R2", "R5") or (v == "R3" and r.random() < 0.5)
        else:
            need_col = v == "R5" or (v in PLAIN and self.view == "iron")
        rgb = np.array(self.col[i]) if need_col else None
        lut = None
        if self.train:
            if v in ENG:
                lut = make_lut(r)
            if r.random() < 0.5:
                px = r.randint(12, 96)
                c, nb = rescale(c, px), rescale(nb, px)
                rgb = rescale(rgb, px) if rgb is not None else None
            if r.random() < 0.5:
                c, nb = c[:, ::-1], nb[:, ::-1]
                rgb = rgb[:, ::-1] if rgb is not None else None
            if r.random() < 0.5:
                c, nb = c[::-1], nb[::-1]
                rgb = rgb[::-1] if rgb is not None else None
            cp = np.ascontiguousarray(c)                                                # the picture is taken before the noise step
            if v in ENG and r.random() < 0.3:
                n = np.random.default_rng(r.randint(0, 1 << 30)).normal(0, r.uniform(1, 5), c.shape)
                c = np.clip(c + n * (c > 8), 0, 255).astype(np.uint8)
            c, nb = np.ascontiguousarray(c), np.ascontiguousarray(nb)
        else:
            cp = c
        if v in ENG:
            x, side = features(c, nb, lut)
            if v != "R0d":
                x = np.concatenate([x, pic(rgb if v == "R5" else gray3(cp))])
        else:
            x, side = pic(rgb if rgb is not None else gray3(cp)), np.zeros(4, np.float32)
        return torch.from_numpy(np.ascontiguousarray(x, np.float32)), torch.from_numpy(side), torch.tensor(float(self.y[i]))


class Net(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        if in_ch == 6:
            w = m.conv1.weight.data
            m.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
            m.conv1.weight.data = torch.cat([w, w], 1) * 0.5
        m.fc = nn.Identity()
        self.cnn = m
        self.side = nn.Sequential(nn.Linear(4, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(512 + 32, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x, s):
        x = nn.functional.interpolate(x, size=128, mode="bilinear", align_corners=False)
        return self.head(torch.cat([self.cnn(x), self.side(s)], 1)).squeeze(1)


def _winit(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(info.dataset.seed * 1000 + wid)


@torch.no_grad()
def predict(model, crop, nb, col, variant, view):
    dl = DataLoader(DS(crop, nb, col, np.zeros(len(crop)), variant, False, view=view), batch_size=512, num_workers=6)
    model.eval()
    out = []
    for x, s, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x.cuda(), s.cuda()).float()).cpu())
    return torch.cat(out).numpy()


def data():
    z = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))
    meta = json.loads(str(z["meta"]))
    col = np.load(os.path.join(P17, "crops_I1.npy"), mmap_mode="r")                     # BGR
    return z["crop"], z["nb"], col, np.array([m["label"] == "hotspot" for m in meta]), np.array([m["group"] for m in meta])


class RGBView:
    """BGR array read as RGB, row by row (keeps the memory map)"""

    def __init__(self, a):
        self.a = a

    def __getitem__(self, i):
        return self.a[i][..., ::-1]

    def __len__(self):
        return len(self.a)


def run(variant, fold, seed, epochs=10, steps=150, bs=128):
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, f"{variant}_{fold}_s{seed}.npz")
    if os.path.exists(dst):
        return
    t0 = time.time()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    crop, nb, col, Y, G = data()
    col = RGBView(col)
    tr = np.nonzero(G != fold)[0]
    y = Y[tr]
    w = np.where(y, 1.0 / max(y.sum(), 1), 3.0 / (~y).sum())
    dl = DataLoader(DS(crop[tr], nb[tr], _Sub(col, tr), y, variant, True, seed=seed), batch_size=bs, num_workers=6, drop_last=True,
                    sampler=WeightedRandomSampler(torch.tensor(w), steps * bs, replacement=True, generator=torch.Generator().manual_seed(seed)), worker_init_fn=_winit)
    model = Net(6 if variant in ("R5", "R5g") else 3).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * steps)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        for x, s, t in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.cuda(non_blocking=True), s.cuda()).float(), t.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    out = {}
    if fold == "all":
        z = np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))
        rows = np.load(os.path.join(P17, "rows_test_fc.npy"))
        tc, tn = z["crop"][rows], z["nb"][rows]
        tcol = RGBView(np.load(os.path.join(P17, "crops_test_fc_native.npy"), mmap_mode="r"))
        for view in VIEWS[variant]:
            out["test_" + view] = predict(model, tc, tn, tcol, variant, view).astype(np.float32)
        if variant in ("R0d", "R1"):                                                   # gray test images too, for the reproduction check
            g = np.setdiff1d(np.arange(len(z["crop"])), rows)
            out["testgray"] = predict(model, z["crop"][g], z["nb"][g], None, variant, "gray" if variant == "R1" else "p").astype(np.float32)
    else:
        va = np.nonzero(G == fold)[0]
        out["idx"] = va
        for view in VIEWS[variant]:
            out[view] = predict(model, crop[va], nb[va], _Sub(col, va), variant, view).astype(np.float32)
    np.savez_compressed(dst, **out)
    msg = f"{variant} {fold} s{seed}: {time.time() - t0:.0f} s"
    if fold != "all" and Y[G == fold].any():
        from dr_bench import ap
        msg += "; AP " + ", ".join(f"{k} {ap(Y[out['idx']], out[k].astype(np.float64)):.3f}" for k in VIEWS[variant])
    print(msg, flush=True)


class _Sub:
    def __init__(self, a, ix):
        self.a, self.ix = a, ix

    def __getitem__(self, i):
        return self.a[int(self.ix[i])]

    def __len__(self):
        return len(self.ix)


def jobs():
    from dr_bench import load
    sites = load()["sites"]
    for seed in SEEDS:
        for fold in sites + ["all"]:
            for v in VARIANTS:
                if not os.path.exists(os.path.join(OUT, f"{v}_{fold}_s{seed}.npz")):
                    print(v, fold, seed)


def stage_eval():
    import sub_build as sb
    import tta_eval as E
    from dr_bench import ap as AP, auc as AUC, load
    from scipy.stats import spearmanr
    D = load()
    Y, G, IMG, sites = D["y"], D["g"], D["img"], D["sites"]
    pos_sites = sorted(set(G[Y]))
    s = sb.scores()
    R0, Dn, J, E4 = s["R"], s["D"], s["J"], s["E4"]
    S, have = {}, {}
    for v in VARIANTS:
        for view in VIEWS[v]:
            per = []
            for seed in SEEDS:
                p = np.full(len(Y), np.nan)
                for f in sites:
                    fp = os.path.join(OUT, f"{v}_{f}_s{seed}.npz")
                    if os.path.exists(fp):
                        z = np.load(fp)
                        p[z["idx"]] = z[view]
                if not np.isnan(p).any():
                    per.append(p)
            if per:
                S[(v, view)], have[(v, view)] = per, len(per)
    macro = lambda sc: float(np.mean([AP(Y[G == g], sc[G == g]) for g in pos_sites]))
    four = lambda r: (r + Dn + J + E4) / 4
    rs = np.random.RandomState(0)
    rows_of = [np.nonzero(IMG == i)[0] for i in range(IMG.max() + 1)]
    boots = [np.concatenate([rows_of[i] for i in rs.randint(0, len(rows_of), len(rows_of))]) for _ in range(500)]

    def boot(a, b):
        d = np.array([AP(Y[ix], a[ix]) - AP(Y[ix], b[ix]) for ix in boots])
        return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    label = {("R0d", "p"): "R0d deployed design, retrained", ("R5g", "p"): "R5g deployed design + gray picture", ("R5", "p"): "R5 deployed design + Ironbow picture",
             ("R1", "gray"): "R1 plain gray, scored on gray", ("R1", "iron"): "R1 plain gray, scored on Ironbow", ("R2", "iron"): "R2 plain Ironbow, scored on Ironbow",
             ("R2", "gray"): "R2 plain Ironbow, scored on gray", ("R3", "gray"): "R3 plain mixed, scored on gray", ("R3", "iron"): "R3 plain mixed, scored on Ironbow"}
    L = ["# Plan 17, phase 2: the ResNet branch retrained on Ironbow colour [training data, labels, every site held out]", "",
         f"26,698 panels, 444 hotspots; hotspots in {', '.join(pos_sites)}. Three deterministic seeds per variant; 'mean of seeds' = the three probabilities averaged. "
         "Seeds completed: " + ", ".join(f"{label[k].split()[0]} {'/'.join(sorted(set(VIEWS[k[0]])))} {n}" for k, n in have.items() if k[1] in ("p", "gray")) + ".", "",
         "## ResNet alone", "",
         "| variant | macro AP per seed | macro AP, mean of seeds | AP G01 | G02 | G03 | G04 | pooled AP | transferred F1 | hotspots found / missed | false alarms |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    res, mean = {}, {}

    def row(name, sc, per=None):
        f1, tp, fp, fn, _ = E.transferred(Y, G, sc)
        res[name] = dict(macro=macro(sc), pooled=AP(Y, sc), f1=f1, tp=tp, fp=fp, fn=fn, per_seed=[macro(p) for p in per] if per else None)
        L.append(f"| {name} | {' / '.join(f'{macro(p):.3f}' for p in per) if per else '–'} | {macro(sc):.3f} | " + " | ".join(f"{AP(Y[G == g], sc[G == g]):.3f}" for g in pos_sites)
                 + f" | {AP(Y, sc):.3f} | {f1:.3f} | {tp} / {fn} | {fp} |")
    row("R0 deployed ResNet (stored score, one model per site, not deterministic)", R0)
    for k in label:
        if k in S:
            mean[k] = np.mean(S[k], 0)
            row(label[k], mean[k], S[k])
    if ("R3", "gray") in S and ("R3", "iron") in S:
        mean[("R3", "both")] = (mean[("R3", "gray")] + mean[("R3", "iron")]) / 2
        S[("R3", "both")] = [(a + b) / 2 for a, b in zip(S[("R3", "gray")], S[("R3", "iron")])]
        label[("R3", "both")] = "R3 plain mixed, mean of gray and Ironbow"
        row(label[("R3", "both")], mean[("R3", "both")], S[("R3", "both")])
    L += ["", "## Does colour help the trained encoder? (same seeds, colour variant minus its gray control)", "",
          "| comparison | macro AP difference per seed | same sign in all seeds | pooled AP difference per seed |", "|---|---|---|---|"]
    pairs = [(("R2", "iron"), ("R1", "gray")), (("R3", "gray"), ("R1", "gray")), (("R3", "iron"), ("R1", "gray")), (("R3", "both"), ("R1", "gray")), (("R5", "p"), ("R5g", "p")), (("R5g", "p"), ("R0d", "p")), (("R5", "p"), ("R0d", "p"))]
    helps = []
    for a, b in pairs:
        if a in S and b in S:
            n = min(len(S[a]), len(S[b]))
            dm = [macro(S[a][i]) - macro(S[b][i]) for i in range(n)]
            dpool = [AP(Y, S[a][i]) - AP(Y, S[b][i]) for i in range(n)]
            same = all(x > 0 for x in dm) or all(x < 0 for x in dm)
            if same and dm[0] > 0 and a[0] in ("R2", "R3", "R5") and b[0] in ("R1", "R5g"):
                helps.append(label[a])
            L.append(f"| {label[a]} − {label[b]} | {' / '.join(f'{x:+.3f}' for x in dm)} | {'yes' if same else 'no'} | {' / '.join(f'{x:+.3f}' for x in dpool)} |")
    L += ["", f"**Declared test 'colour helps the trained encoder':** {', '.join(helps) if helps else 'no variant'}.", "",
          "## The four-score mean with the ResNet score replaced", "",
          "Four-score mean = (ResNet + DINOv3 + hand-made J + network E4) / 4; only the ResNet score changes (mean of the seeds). Interval: 90%, images resampled 500 times.", "",
          "| ResNet score | four-score AP | change against the stored control | 90% interval | change against the same family's gray control | 90% interval | transferred F1 | hotspots found / missed | false alarms |",
          "|---|---|---|---|---|---|---|---|---|"]
    base = four(R0)
    f0 = E.transferred(Y, G, base)
    L.append(f"| R0 deployed ResNet (stored control) | {AP(Y, base):.4f} | – | – | – | – | {f0[0]:.3f} | {f0[1]} / {f0[3]} | {f0[2]} |")
    gctrl = {"R2": ("R1", "gray"), "R3": ("R1", "gray"), "R1": None, "R5": ("R5g", "p"), "R5g": ("R0d", "p"), "R0d": None}
    works, ens = [], {}
    for k in label:
        if k not in mean:
            continue
        s4 = four(mean[k])
        f1, tp, fp, fn, _ = E.transferred(Y, G, s4)
        lo, hi = boot(s4, base)
        g = gctrl[k[0]]
        if g is not None and g in mean:
            glo, ghi = boot(s4, four(mean[g]))
            gd = AP(Y, s4) - AP(Y, four(mean[g]))
            gtxt = f"{gd:+.4f} | {glo:+.4f} .. {ghi:+.4f}"
        else:
            glo, gtxt = None, "– | –"
        ens[label[k]] = dict(ap4=AP(Y, s4), d=AP(Y, s4) - AP(Y, base), lo=lo, hi=hi, f1=f1, glo=glo)
        if k[0] in ("R2", "R3", "R5") and lo > 0 and (glo is not None and glo > 0) and f1 >= f0[0]:
            works.append(label[k])
        L.append(f"| {label[k]} | {AP(Y, s4):.4f} | {AP(Y, s4) - AP(Y, base):+.4f} | {lo:+.4f} .. {hi:+.4f} | {gtxt} | {f1:.3f} | {tp} / {fn} | {fp} |")
    L += ["", f"**Declared test 'it works for the method':** {', '.join(works) if works else 'no variant passes'}.", ""]
    # real false colour
    T = {}
    for v in VARIANTS:
        for view in VIEWS[v]:
            ps = [np.load(os.path.join(OUT, f"{v}_all_s{seed}.npz"))["test_" + view] for seed in SEEDS if os.path.exists(os.path.join(OUT, f"{v}_all_s{seed}.npz"))]
            if ps:
                T[(v, view)] = np.mean(ps, 0).astype(np.float64)
    if T:
        col = s["colour"]
        r0, tj = s["r"][col], s["j"][col]
        v16 = (s["is_hs"] | (s["is_panel"] & sb.v16_mark()[0]))[col]
        te4 = lambda r: (r + s["d"][col] + tj + s["e4"][col]) / 4
        top = lambda x: set(np.argsort(-x)[:int(v16.sum())].tolist())
        L += ["## The real false-colour test boxes [test, no labels; nothing fitted on them]", "",
              "Models trained on all training panels (mean of the seeds). 'gray' = the box cut from the BT.601 gray version (today's pipeline); 'Ironbow' = the box cut from the original colour image.", "",
              f"| ResNet score on the 16,364 false-colour boxes | boxes ≥ 0.5 | rank correlation with the deployed score | agreement with the hand-made measure (AUC for J ≥ 0.5) | of v16's {int(v16.sum())} "
              f"false-colour hotspots: score ≥ 0.5 | four-score mean: the {int(v16.sum())} highest boxes shared with today's |", "|---|---|---|---|---|---|",
              f"| R0 deployed ResNet (stored) | {int((r0 >= .5).sum()):,} | 1.00 | {AUC(tj >= .5, r0):.3f} | {int((r0[v16] >= .5).sum())} | {int(v16.sum())} |"]
        tl = {("R0d", "p"): "R0d deployed design, retrained", ("R5g", "p"): "R5g + gray picture", ("R5", "p"): "R5 + Ironbow picture (native colour)", ("R1", "gray"): "R1 plain gray, on gray",
              ("R2", "iron"): "R2 plain Ironbow, on native colour", ("R2", "gray"): "R2 plain Ironbow, on gray", ("R3", "gray"): "R3 plain mixed, on gray", ("R3", "iron"): "R3 plain mixed, on native colour"}
        for k, name in tl.items():
            if k in T:
                d = T[k]
                L.append(f"| {name} | {int((d >= .5).sum()):,} | {spearmanr(d, r0)[0]:.2f} | {AUC(tj >= .5, d):.3f} | {int((d[v16] >= .5).sum())} | {len(top(te4(d)) & top(te4(r0)))} |")
        L.append("")
    json.dump(dict(alone=res, ensemble=ens, helps=helps, works=works, seeds={f"{k[0]}|{k[1]}": n for k, n in have.items()}), open(os.path.join(P17, "resnet_eval.json"), "w"), indent=1)
    open(os.path.join(P17, "ironbow_resnet_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--variant"), ap_.add_argument("--fold"), ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--jobs", action="store_true"), ap_.add_argument("--stage")
    a = ap_.parse_args()
    if a.jobs:
        jobs()
    elif a.stage == "eval":
        stage_eval()
    else:
        run(a.variant, a.fold, a.seed)
