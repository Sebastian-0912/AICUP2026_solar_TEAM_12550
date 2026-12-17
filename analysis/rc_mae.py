"""plan/19 step 1: a masked autoencoder (MAE) that has only seen NORMAL panels, and its reconstruction error as a gate for hotspots.

Idea: a model that can fill in hidden parts of a normal panel cannot fill in a hot spot, so a large reconstruction error means
"this panel has something a normal panel does not".
  input     the 96 x 96 gray crop of a panel (outputs/crops/IR/gt.npz), as (gray - median of the image's panels) / noise scale of
            the image, clipped to -8 .. 16 and divided by 8; pixels of the black mask are 0 and are excluded from the loss
  model     patches of 8 x 8 (144 per panel); encoder: 6 transformer layers of width 192 on the visible patches; decoder: 2 layers of
            width 128; 50 - 75% of the patches hidden in training; loss = squared error on the hidden, valid pixels
  training  NORMAL panels of the training sites only (training images only, no test image), flips as augmentation; one model per
            held-out site (its panels are never in the training of its model) and one model on all sites for the test boxes
  score     every patch is hidden once in each of two random half / half splits; error = how much HOTTER a pixel is than predicted,
            in noise units; panel score = mean of the largest 1% of its valid pixels ('p1'); also the 3 worst patches ('pt3') and
            the absolute error ('a1'). Primary score 'z_p1' = p1 as a robust z-score among the panels of the same image (images with
            fewer than 4 panels: among all scored panels).
Use (declared in plan/19 before any result; reference = the scores of v45, four-score AP 0.9239, transferred F1 0.821):
  gate        a hotspot decision of the four-score mean is kept only if z_p1 >= a threshold taken from the other sites
  fifth score logistic map of z_p1 fitted on the other sites, added to the mean with weight 1/5
  'gate works'  = transferred F1 above the reference and at most 2% of the found hotspots lost
  'score works' = four-score AP above the reference with an image-grouped 90% bootstrap interval above 0, no loss of F1
Stages: train --fold <site|all>, score --fold <site|all>, eval (tables, false-colour check, gallery, candidate files if declared so)
Outputs: outputs/plan19_reconstruction/ mae/<fold>.pt, scores/<fold>.npz, gate.md, candidates.md, index.html
Usage (repo root, env AICUP): python analysis/rc_mae.py --stage train --fold G02 | --stage score --fold G02 | --stage eval
"""
import argparse, glob, json, os, sys, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", os.environ.get("RC_OUT", "plan19_reconstruction"))
STEPS = int(os.environ.get("RC_MAE_STEPS", 4000))
P, S, NP = 8, 96, 144


def norm_stats(c, nb):
    """-> median and robust noise scale of the image's panels (from the neighbours' median crop; from the crop itself if there is none)"""
    v = nb[nb > 8]
    if v.size < 20:
        v = c[c > 8]
    if v.size < 20:
        return 0.0, 4.0
    v = v.astype(np.float32)
    m = np.median(v)
    return float(m), float(np.median(np.abs(v - m)) * 1.4826 + 2.0)


def prepare(crop, nb):
    """uint8 (N, 96, 96) x 2 -> x float16 (N, 96, 96) in units of 8 noise scales, valid bool"""
    X = np.zeros(crop.shape, np.float16)
    V = crop > 8
    for i in range(len(crop)):
        m, s = norm_stats(crop[i], nb[i])
        X[i] = np.clip((crop[i].astype(np.float32) - m) / s, -8, 16) / 8 * V[i]
    return X, V


def patchify(a):
    B = a.shape[0]
    return a.reshape(B, S // P, P, S // P, P).permute(0, 1, 3, 2, 4).reshape(B, NP, P * P)


def unpatchify(a):
    B = a.shape[0]
    return a.reshape(B, S // P, S // P, P, P).permute(0, 1, 3, 2, 4).reshape(B, S, S)


class MAE(nn.Module):
    def __init__(self, dim=192, depth=6, heads=6, ddim=128, ddepth=2):
        super().__init__()
        self.embed = nn.Linear(2 * P * P, dim)
        self.pos = nn.Parameter(torch.randn(1, NP, dim) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), depth)
        self.norm = nn.LayerNorm(dim)
        self.d_embed = nn.Linear(dim, ddim)
        self.v_embed = nn.Linear(P * P, ddim)                                          # the black mask of every patch is known to the decoder
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, ddim))
        self.dpos = nn.Parameter(torch.randn(1, NP, ddim) * 0.02)
        self.dec = nn.TransformerEncoder(nn.TransformerEncoderLayer(ddim, 4, ddim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), ddepth)
        self.dnorm = nn.LayerNorm(ddim)
        self.out = nn.Linear(ddim, P * P)

    def forward(self, xp, vp, shuffle, n_keep):
        """xp, vp: (B, 144, 64); shuffle: (B, 144) permutation, the first n_keep patches are visible -> prediction (B, 144, 64)"""
        B = xp.shape[0]
        tok = self.embed(torch.cat([xp, vp], -1)) + self.pos
        keep = shuffle[:, :n_keep]
        h = self.norm(self.enc(torch.gather(tok, 1, keep[..., None].expand(-1, -1, tok.shape[-1]))))
        d = torch.cat([self.d_embed(h), self.mask_tok.expand(B, NP - n_keep, -1).to(h.dtype)], 1)
        restore = torch.argsort(shuffle, 1)
        d = torch.gather(d, 1, restore[..., None].expand(-1, -1, d.shape[-1])) + self.dpos + self.v_embed(vp)
        return self.out(self.dnorm(self.dec(d)))


def load_train():
    from dr_bench import load
    D = load()
    return D, D["crop"], D["nb"], D["y"], D["g"], D["img"]


def stage_train(fold, seed=0):
    os.makedirs(os.path.join(OUT, "mae"), exist_ok=True)
    dst = os.path.join(OUT, "mae", f"{fold}.pt")
    if os.path.exists(dst):
        return
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.manual_seed(seed)
    D, crop, nb, Y, G, _ = load_train()
    tr = np.nonzero((G != fold) & ~Y)[0]                                                # normal panels of the training sites only
    X, V = prepare(crop[tr], nb[tr])
    X, V = torch.from_numpy(X).cuda(), torch.from_numpy(V).cuda()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    model = MAE().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.05)
    warm = min(200, STEPS // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + np.cos(np.pi * (t - warm) / max(STEPS - warm, 1))))
    t0, tot = time.time(), 0.0
    model.train()
    for it in range(STEPS):
        idx = torch.randint(0, len(X), (256,), device="cuda", generator=gen)
        x, v = X[idx].float(), V[idx].float()
        fl = torch.rand(256, 2, device="cuda", generator=gen) < 0.5
        x = torch.where(fl[:, 0, None, None], x.flip(2), x)
        v = torch.where(fl[:, 0, None, None], v.flip(2), v)
        x = torch.where(fl[:, 1, None, None], x.flip(1), x)
        v = torch.where(fl[:, 1, None, None], v.flip(1), v)
        xp, vp = patchify(x), patchify(v)
        ratio = 0.5 + 0.25 * float(torch.rand(1, device="cuda", generator=gen))
        n_keep = int(round(NP * (1 - ratio)))
        shuffle = torch.argsort(torch.rand(256, NP, device="cuda", generator=gen), 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xp, vp, shuffle, n_keep)
        hid = torch.ones(256, NP, device="cuda")
        hid.scatter_(1, shuffle[:, :n_keep], 0.0)
        w = vp * hid[..., None]
        loss = (((pred.float() - xp) ** 2) * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
        if (it + 1) % 500 == 0 or it + 1 == STEPS:
            print(f"MAE {fold}: step {it + 1}/{STEPS}, loss {tot / (500 if (it + 1) % 500 == 0 else (it + 1) % 500):.5f}, {time.time() - t0:.0f} s", flush=True)
            tot = 0.0
    torch.save(model.state_dict(), dst)


@torch.no_grad()
def reconstruct(model, X, V, seed=0, splits=2, bs=512):
    """-> positive error map and reconstruction (N, 96, 96) float32 on the CPU, averaged over the splits"""
    gen = torch.Generator(device="cuda").manual_seed(1000 + seed)
    E = np.zeros(X.shape, np.float32)
    A = np.zeros(X.shape, np.float32)
    Rr = np.zeros(X.shape, np.float32)
    model.eval()
    for s0 in range(0, len(X), bs):
        x, v = torch.from_numpy(X[s0:s0 + bs]).cuda().float(), torch.from_numpy(V[s0:s0 + bs]).cuda().float()
        xp, vp = patchify(x), patchify(v)
        B = len(x)
        rec = torch.zeros(B, NP, P * P, device="cuda")
        for _ in range(splits):
            shuffle = torch.argsort(torch.rand(B, NP, device="cuda", generator=gen), 1)
            for half in (shuffle, shuffle.flip(1)):                                    # each half hidden once
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(xp, vp, half, NP // 2).float()
                hid = torch.ones(B, NP, device="cuda")
                hid.scatter_(1, half[:, :NP // 2], 0.0)
                rec += pred * hid[..., None] / splits
        r = unpatchify(rec)
        d = (x - r) * 8 * v
        E[s0:s0 + bs], A[s0:s0 + bs], Rr[s0:s0 + bs] = d.clamp(min=0).cpu().numpy(), d.abs().cpu().numpy(), (r * v).cpu().numpy()
    return E, A, Rr


def panel_scores(E, A, V):
    """-> dict of raw panel scores"""
    N = len(E)
    p1, a1, pt3 = np.zeros(N), np.zeros(N), np.zeros(N)
    for i in range(N):
        v = V[i]
        n = int(v.sum())
        if n < 50:
            continue
        k = max(10, n // 100)
        p1[i] = np.sort(E[i][v])[-k:].mean()
        a1[i] = np.sort(A[i][v])[-k:].mean()
        ep = E[i].reshape(12, 8, 12, 8).transpose(0, 2, 1, 3).reshape(144, 64)
        vp = v.reshape(12, 8, 12, 8).transpose(0, 2, 1, 3).reshape(144, 64)
        ok = vp.sum(1) >= 16
        pm = np.where(ok, (ep * vp).sum(1) / np.maximum(vp.sum(1), 1), 0)
        pt3[i] = np.sort(pm)[-3:].mean()
    return dict(p1=p1, a1=a1, pt3=pt3)


def zscore(s, img):
    """robust z-score among the panels of the same image; images with fewer than 4 panels use all scored panels"""
    gm = np.median(s)
    gs = np.median(np.abs(s - gm)) * 1.4826 + 1e-6
    out = (s - gm) / gs
    for i in np.unique(img):
        m = img == i
        if m.sum() >= 4:
            med = np.median(s[m])
            mad = np.median(np.abs(s[m] - med)) * 1.4826
            out[m] = (s[m] - med) / max(mad, 0.5 * gs)
    return out


def stage_score(fold, seed=0):
    os.makedirs(os.path.join(OUT, "scores"), exist_ok=True)
    dst = os.path.join(OUT, "scores", f"{fold}.npz")
    if os.path.exists(dst):
        return
    model = MAE().cuda()
    model.load_state_dict(torch.load(os.path.join(OUT, "mae", f"{fold}.pt")))
    rs = np.random.RandomState(0)
    if fold == "all":
        z = np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))
        meta = json.loads(str(z["meta"]))
        crop, nb = z["crop"], z["nb"]
        idx = np.arange(len(crop))
        img = np.unique([m["key"] for m in meta], return_inverse=True)[1]
        col = np.array([m["colour"] for m in meta])
        hs = np.array([m["label"] == "hotspot" for m in meta])
        show = np.concatenate([rs.choice(np.nonzero(col & hs)[0], 12, replace=False), rs.choice(np.nonzero(col & ~hs)[0], 12, replace=False),
                               rs.choice(np.nonzero(~col & hs)[0], 6, replace=False)])
    else:
        D, crop_all, nb_all, Y, G, IMG = load_train()
        idx = np.nonzero(G == fold)[0]
        crop, nb, img = crop_all[idx], nb_all[idx], IMG[idx]
        yy = Y[idx]
        pos, neg = np.nonzero(yy)[0], np.nonzero(~yy)[0]
        show = np.concatenate([pos[rs.permutation(len(pos))[:4]], neg[rs.permutation(len(neg))[:2]]]).astype(int)
    X, V = prepare(crop, nb)
    E, A, Rr = reconstruct(model, X, V, seed)
    sc = panel_scores(E, A, V)
    out = dict(idx=idx, **{k: v.astype(np.float32) for k, v in sc.items()}, **{"z_" + k: zscore(v, img).astype(np.float32) for k, v in sc.items()},
               show=show, show_in=crop[show], show_rec=Rr[show].astype(np.float16), show_err=E[show].astype(np.float16), show_x=X[show])
    np.savez_compressed(dst, **out)
    print(f"scores {fold}: {len(idx)} panels, median p1 {np.median(sc['p1']):.2f}", flush=True)


def v45_state():
    """the scores and the hotspot marks of v45, and a builder that reproduces the v45 file (pattern of analysis/p17_candidate.py)"""
    import ck_register as R
    import sub_build as sb
    from ck_resnet import OUT as CK
    from dr_bench import load
    from p17_resnet import OUT as RN, P17, SEEDS
    D = load()
    Y, sites = D["y"], D["sites"]
    s = sb.scores()
    colour, is_hs, is_panel = s["colour"], s["is_hs"], s["is_panel"]
    per = []
    for seed in SEEDS:
        p = np.full(len(Y), np.nan)
        for f in sites:
            z = np.load(os.path.join(RN, f"R0d_{f}_s{seed}.npz"))
            p[z["idx"]] = z["p"]
        per.append(p)
    R3 = np.mean(per, 0)
    rows_fc = np.load(os.path.join(P17, "rows_test_fc.npy"))
    rows_g = np.setdiff1d(np.arange(len(colour)), rows_fc)
    r3 = np.zeros(len(colour))
    for seed in SEEDS:
        z = np.load(os.path.join(RN, f"R0d_all_s{seed}.npz"))
        r3[rows_fc] += z["test_p"] / len(SEEDS)
        r3[rows_g] += z["testgray"] / len(SEEDS)
    Dt = np.load(os.path.join(ROOT, "outputs/plan16/gt_variants.npz"))["G9_logit"].astype(np.float64)
    dt = np.load(os.path.join(ROOT, "outputs/plan16/test_scores_G9_logit.npz"))["dino_tta"].astype(np.float64)
    m, t3, t4, x4 = sb.rule_marks(R3, Dt, s["J"], s["E4"], r3, dt, s["j"], s["e4"], colour)
    m16 = sb.v16_mark()[0]
    fc = is_panel & colour
    idx = np.nonzero(fc)[0]
    m = m.copy()
    m[fc] = False
    m[idx[np.argsort(-x4[idx], kind="stable")[:int((m16 & fc).sum())]]] = True
    rows, stems, img, paths, box, rof = R.setup("test")
    crack = np.load(os.path.join(CK, "tracks.npz"))["crack"]
    cand = np.load(os.path.join(CK, "candidates_2frames.npz"), allow_pickle=True)["add"]
    add = {(k, int(i)): sb.CRACK_BOARD for k, i in cand}
    far = [(f"test/EO/image/{rows[i]['stem']}.jpg", int(rows[i]["idx"])) for i in np.nonzero(crack)[0] if len(rof[img[i]]) > 40]
    build = lambda mk: sb.build((is_hs | (is_panel & mk)) & is_panel, crack_add=add, crack_del=far)
    f45 = glob.glob(os.path.join(ROOT, "submissions", "*_v45_*.json"))[0]
    same = sb.text(build(m)) == open(f45, encoding="utf-8").read()
    return dict(D=D, s=s, R3=R3, Dt=Dt, r3=r3, dt=dt, base=(R3 + Dt + s["J"] + s["E4"]) / 4, mark=m, x4=x4, build=build, reproduces_v45=same, sb=sb)


def stage_eval():
    import tta_eval as E_
    from dr_bench import ap as AP, auc as AUC
    St = v45_state()
    D, s, base, sb = St["D"], St["s"], St["base"], St["sb"]
    Y, G, IMG = D["y"], D["g"], D["img"]
    have = [f for f in D["sites"] if os.path.exists(os.path.join(OUT, "scores", f"{f}.npz"))]
    names = ["z_p1", "p1", "z_pt3", "z_a1"]
    Sc = {n: np.full(len(Y), np.nan) for n in names}
    for f in have:
        z = np.load(os.path.join(OUT, "scores", f"{f}.npz"))
        for n in names:
            Sc[n][z["idx"]] = z[n]
    ok = np.isin(G, have)
    Yk, Gk, Ik, bk = Y[ok], G[ok], IMG[ok], base[ok]
    f0, tp0, fp0, fn0, pred = E_.transferred(Yk, Gk, bk)
    pos_sites = sorted(set(Gk[Yk]))
    rs = np.random.RandomState(0)
    ui = np.unique(Ik)
    rows_of = [np.nonzero(Ik == i)[0] for i in ui]
    boots = [np.concatenate([rows_of[i] for i in rs.randint(0, len(rows_of), len(rows_of))]) for _ in range(500)]
    f1c = lambda y, p: 2 * (y & p).sum() / max(2 * (y & p).sum() + (~y & p).sum() + (y & ~p).sum(), 1)

    def gate(S_):
        """threshold of a site = the one that gives the best F1 of the gated decisions on the other sites"""
        g = np.zeros(len(Yk), bool)
        thr = {}
        for site in sorted(set(Gk)):
            o = Gk != site
            cand = np.unique(np.quantile(S_[o & pred], np.linspace(0, 0.6, 61))) if (o & pred).any() else np.array([-np.inf])
            best = max(cand, key=lambda t: f1c(Yk[o], pred[o] & (S_[o] >= t)))
            thr[site] = float(best)
            m = Gk == site
            g[m] = pred[m] & (S_[m] >= best)
        return g, thr
    L = ["# Plan 19, step 1: MAE reconstruction error as a gate for hotspots", "",
         f"MAE trained on normal panels of the training sites only, one model per held-out site ({len(have)} of {len(D['sites'])} sites scored: {', '.join(have)}). "
         f"Reference = v45's four-score mean on these sites: AP {AP(Yk, bk):.4f}, transferred F1 {f0:.3f} ({tp0} found / {fn0} missed, {fp0} false alarms). "
         f"The candidate builder reproduces the v45 file byte for byte: {St['reproduces_v45']}.", "",
         "## 1. The reconstruction score alone [training data, labels, every site held out]", "",
         "| score | " + " | ".join(f"AP {g}" for g in pos_sites) + " | pooled AP | pooled AUC | median score: hotspots / normal panels |", "|---|" + "---|" * (len(pos_sites) + 3)]
    lab = {"z_p1": "z_p1: hotter than predicted, largest 1% of pixels, z-score in the image (primary)", "p1": "p1: the same without the z-score", "z_pt3": "z_pt3: three worst patches, z-score",
           "z_a1": "z_a1: absolute error, largest 1%, z-score"}
    for n in names:
        v = Sc[n][ok]
        L.append(f"| {lab[n]} | " + " | ".join(f"{AP(Yk[Gk == g], v[Gk == g]):.3f}" for g in pos_sites) + f" | {AP(Yk, v):.3f} | {AUC(Yk, v):.3f} | {np.median(v[Yk]):.1f} / {np.median(v[~Yk]):.1f} |")
    L += ["", "## 2. As a gate on the decisions of the four-score mean [training data, labels, every site held out]", "",
          "A hotspot decision is kept only if the score is at least the threshold of its site (taken from the other sites).", "",
          "| gate | hotspots found / missed | share of the reference's found hotspots kept | false alarms | of the reference's false alarms removed | transferred F1 | change | 90% interval |",
          "|---|---|---|---|---|---|---|---|", f"| none (v45) | {tp0} / {fn0} | 100% | {fp0} | – | {f0:.3f} | – | – |"]
    res = {}
    for n in names:
        v = Sc[n][ok]
        g, thr = gate(v)
        tp, fp, fn = int((g & Yk).sum()), int((g & ~Yk).sum()), int((~g & Yk).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        d = np.array([f1c(Yk[ix], g[ix]) - f1c(Yk[ix], pred[ix]) for ix in boots])
        res[n] = dict(tp=tp, fp=fp, fn=fn, f1=f1, kept=tp / max(tp0, 1), lo=float(np.quantile(d, .05)), hi=float(np.quantile(d, .95)), thr=thr, gated=g)
        L.append(f"| {n} | {tp} / {fn} | {tp / max(tp0, 1):.1%} | {fp} | {(fp0 - fp) / max(fp0, 1):.0%} | {f1:.3f} | {f1 - f0:+.3f} | {res[n]['lo']:+.3f} .. {res[n]['hi']:+.3f} |")
    pr = res["z_p1"]
    gate_ok = pr["f1"] > f0 and pr["kept"] >= 0.98
    gate_neutral = pr["f1"] >= f0 - 0.002 and pr["kept"] >= 0.98
    L += ["", f"**Declared test 'gate works' (primary score z_p1: F1 above {f0:.3f}, at least 98% of the found hotspots kept): {'PASSED' if gate_ok else 'not passed'}.**", "",
          "Per site (primary gate): " + "; ".join(f"{g}: threshold {pr['thr'][g]:.1f}, {int((pr['gated'] & Yk & (Gk == g)).sum())} of {int((pred & Yk & (Gk == g)).sum())} found hotspots kept, "
                                                  f"{int((pr['gated'] & ~Yk & (Gk == g)).sum())} of {int((pred & ~Yk & (Gk == g)).sum())} false alarms left" for g in sorted(set(Gk)) if (pred & (Gk == g)).any()) + ".", "",
          "## 3. As a fifth score in the mean [training data, labels, every site held out]", ""]
    from sklearn.linear_model import LogisticRegression
    v = Sc["z_p1"][ok]
    p5 = np.zeros(len(Yk))
    for site in sorted(set(Gk)):
        o = Gk != site
        lr = LogisticRegression(class_weight="balanced", C=1.0).fit(np.clip(v[o], -20, 60)[:, None], Yk[o])
        p5[Gk == site] = lr.predict_proba(np.clip(v[Gk == site], -20, 60)[:, None])[:, 1]
    x5 = (4 * bk + p5) / 5
    f5 = E_.transferred(Yk, Gk, x5)
    d5 = np.array([AP(Yk[ix], x5[ix]) - AP(Yk[ix], bk[ix]) for ix in boots])
    score_ok = np.quantile(d5, .05) > 0 and f5[0] >= f0
    L += [f"Five-score mean: AP {AP(Yk, x5):.4f} ({AP(Yk, x5) - AP(Yk, bk):+.4f}, 90% interval {np.quantile(d5, .05):+.4f} .. {np.quantile(d5, .95):+.4f}), transferred F1 {f5[0]:.3f} "
          f"({f5[1]} found / {f5[3]} missed, {f5[2]} false alarms). **Declared test 'score works': {'PASSED' if score_ok else 'not passed'}.**", ""]
    # ---- test boxes
    cand_txt = ["# Plan 19: candidate files from the MAE gate", ""]
    pt = os.path.join(OUT, "scores", "all.npz")
    check_ok = False
    if os.path.exists(pt) and len(have) > 0:
        zt = np.load(pt)
        zs = zt["z_p1"].astype(np.float64)
        col, is_hs, is_panel, mk, x4 = s["colour"], s["is_hs"], s["is_panel"], St["mark"], St["x4"]
        tstar = float(np.median(list(pr["thr"].values())))
        addm = is_panel & mk
        L += ["## 4. The test boxes [test, no labels; the MAE of this part is trained on all training sites, on no test image]", "",
              f"Gate threshold used here: {tstar:.1f} (median of the site thresholds of section 2).", "",
              "| group of test panels | panels | median score | share passing the gate |", "|---|---|---|---|"]
        grp = []
        for cname, cm in (("false colour", col), ("gray", ~col)):
            a_ = cm & is_hs
            grp.append((f"{cname}: hotspots from the detector", a_))
            ad = np.nonzero(cm & addm)[0]
            ad = ad[np.argsort(-x4[ad])]
            for k, part in enumerate(np.array_split(ad, 3 if cname == "false colour" else 1)):
                mm = np.zeros(len(col), bool)
                mm[part] = True
                grp.append((f"{cname}: added by our scores" + (f", {['highest', 'middle', 'lowest'][k]} third by four-score mean" if cname == "false colour" else ""), mm))
            un = np.nonzero(cm & is_panel & ~mk)[0]
            un = un[np.argsort(-x4[un])]
            mm = np.zeros(len(col), bool)
            mm[un[:422]] = True
            grp.append((f"{cname}: not marked, the 422 with the highest four-score mean", mm))
            mm2 = np.zeros(len(col), bool)
            mm2[un[422:]] = True
            grp.append((f"{cname}: not marked, all others", mm2))
        share = {}
        for name, mm in grp:
            share[name] = float((zs[mm] >= tstar).mean()) if mm.any() else float("nan")
            L.append(f"| {name} | {int(mm.sum()):,} | {np.median(zs[mm]):.1f} | {share[name]:.0%} |")
        A_, U_ = col & is_hs, col & is_panel & ~mk
        sel = A_ | U_
        dtv = np.load(os.path.join(ROOT, "outputs/plan16/test_scores_G9_logit.npz"))["dino_tta"]
        L += ["", f"Detector's false-colour hotspots against unmarked false-colour panels, AUC: reconstruction score {AUC(A_[sel], zs[sel]):.3f}; for scale, v45's DINOv3 score {AUC(A_[sel], dtv[sel]):.3f}, "
              f"hand-made J {AUC(A_[sel], s['j'][sel]):.3f}.", ""]
        pa, pe = share["false colour: hotspots from the detector"], share["false colour: not marked, the 422 with the highest four-score mean"]
        check_ok = pa - pe >= 0.15
        build_files = gate_ok or (gate_neutral and check_ok)
        cand_txt += [f"Gate test on training data: {'passed' if gate_ok else 'neutral' if gate_neutral else 'failed'}. False-colour check (detector's hotspots passing {pa:.0%}, "
                     f"best unmarked band passing {pe:.0%}; needs a margin of 15 points): {'passed' if check_ok else 'not passed'}.", ""]
        if build_files and St["reproduces_v45"]:
            passg = zs >= tstar
            m_gate = mk & (passg | ~is_panel)
            fc = is_panel & col
            idx = np.nonzero(fc)[0]
            order = idx[np.lexsort((-x4[idx], ~passg[idx]))]                           # passing panels first, then by four-score mean
            m_rank = mk.copy()
            m_rank[fc] = False
            m_rank[order[:int((mk & fc).sum())]] = True
            day = time.strftime("%Y%m%d")
            cand_txt += ["| file | content | hotspots: gray / false colour | against v45: added / removed |", "|---|---|---|---|"]
            hot45 = is_hs | (is_panel & mk)
            for ver, nm, mm, what in (("v47", f"{day}_v47_v45-mae-gate.json", m_gate, "v45 with the MAE gate on the hotspots our scores add (fewer marks)"),
                                      ("v48", f"{day}_v48_v45-mae-gate-count-matched.json", m_rank, "v45, false-colour panels that pass the gate ranked first, same number of marks")):
                sub = St["build"](mm)
                sb.write(sub, nm, os.path.join(ROOT, "outputs", ver))
                hot = is_hs | (is_panel & mm)
                n_ = sb.counts(sub)
                cand_txt.append(f"| `{nm}` | {what} | {int((hot & ~col).sum())} / {int((hot & col).sum())} | +{int((hot & ~hot45).sum())} / −{int((hot45 & ~hot).sum())} |")
                cand_txt.append(f"| | objects {sum(n_.values()):,} (panel {n_['solar_panel']:,} / hotspot {n_['hotspot']:,} / crack {n_['crack']}) | | |")
            cand_txt += ["", "Not uploaded. Run `python data/evaluation_kit/make_submission.py --check submissions/<file>` on each."]
        else:
            cand_txt.append("No file built: the declared conditions are not met." if St["reproduces_v45"] else "No file built: the builder does not reproduce v45.")
    else:
        cand_txt.append("No test scores yet.")
    open(os.path.join(OUT, "gate.md"), "w").write("\n".join(L) + "\n")
    open(os.path.join(OUT, "candidates.md"), "w").write("\n".join(cand_txt) + "\n")
    json.dump(dict(sites=have, f1_ref=f0, gate={n: {k: v for k, v in r.items() if k != "gated"} for n, r in res.items()}, gate_works=bool(gate_ok), score_works=bool(score_ok),
                   fc_check=bool(check_ok)), open(os.path.join(OUT, "gate.json"), "w"), indent=1)
    gallery(have)
    print("\n".join(L + [""] + cand_txt))


def gallery(have):
    """input, reconstruction and error map for a few labelled training panels and test boxes"""
    D, crop, nb, Y, G, IMG = load_train()
    d = os.path.join(OUT, "g")
    os.makedirs(d, exist_ok=True)
    H = ["<!doctype html><meta charset='utf-8'><title>Plan 19: MAE reconstruction</title><style>body{background:#111;color:#ddd;font:14px sans-serif;margin:12px}img{width:100%;display:block}"
         ".g{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.c{background:#1c1c1c;padding:4px}.t{font-size:12px;padding:3px 0}h3{margin:24px 0 6px;border-top:1px solid #444;padding-top:10px}</style>",
         "<h2>Plan 19: what the MAE rebuilds, and what it cannot</h2>",
         "<p>Each tile: the panel as the MAE sees it (left), what the MAE rebuilds when the patches are hidden (middle), and where the panel is HOTTER than rebuilt (right, brighter = larger error). "
         "The MAE has only seen normal panels of other sites. Numbers: p1 = mean of the largest 1% of the error (noise units), z = the same as a z-score among the panels of the image.</p>"]

    def tile(x, rec, err, name):
        sc = lambda a: np.clip((a.astype(np.float32) + 1) / 3 * 255, 0, 255).astype(np.uint8)
        e = cv2.applyColorMap(np.clip(err.astype(np.float32) / 12 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        im = np.hstack([cv2.cvtColor(sc(x), cv2.COLOR_GRAY2BGR), cv2.cvtColor(sc(rec), cv2.COLOR_GRAY2BGR), e])
        cv2.imwrite(os.path.join(d, name), cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    for f in have + (["all"] if os.path.exists(os.path.join(OUT, "scores", "all.npz")) else []):
        z = np.load(os.path.join(OUT, "scores", f"{f}.npz"))
        H.append(f"<h3>{'test boxes (MAE trained on all training sites)' if f == 'all' else 'held-out training site ' + f}</h3><div class=g>")
        if f == "all":
            meta = json.loads(str(np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))["meta"]))
        for k, i in enumerate(z["show"]):
            tile(z["show_x"][k], z["show_rec"][k], z["show_err"][k], f"{f}_{k}.png")
            if f == "all":
                cap = f"{os.path.basename(meta[i]['key'])[:-4]} · {'false colour' if meta[i]['colour'] else 'gray'} · detector: {meta[i]['label']}"
            else:
                cap = f"{D['meta'][z['idx'][i]]['stem']} · <b>{'HOTSPOT' if Y[z['idx'][i]] else 'normal'}</b>"
            H.append(f"<div class=c><img src='g/{f}_{k}.png'><div class=t>{cap} · p1 {z['p1'][i]:.1f} · z {z['z_p1'][i]:.1f}</div></div>")
        H.append("</div>")
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(H))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "score", "eval"])
    ap.add_argument("--fold", default="all")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "train":
        stage_train(a.fold)
    elif a.stage == "score":
        stage_score(a.fold)
    else:
        stage_eval()
