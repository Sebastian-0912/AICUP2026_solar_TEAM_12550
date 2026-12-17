"""Plan 22, step 3: the two scores without a network of their own (DINOv3 linear layer, hand-made model) with the reflection module.

  --stage feat   frozen DINOv3 features (analysis/dino_feats.py::Extractor) of
                 - the rows whose crop is touched by a real EO glare map, cleaned: stored view, 3 flips, 6 moved / scaled views, and the
                   brightness-remapped copy (the LUT sequence of dino_feats.py replayed, so the row keeps its own remap)
                 - one painted copy of every training crop (outputs/reflect/copy.npy), gray and remapped
                 - the test bench (bench_in / bench_cut, stored view only)
                 -> outputs/reflect/dino/*.npy
  --stage fit    the linear layer per held-out site (analysis/tta_eval.py::fit_params, unchanged recipe):
                 S  stored features (must give the stored held-out scores back)
                 A  cleaned real rows
                 B  A + one painted copy per training crop (even rows gray, odd rows remapped), label unchanged -> one third of the rows painted
                 held-out site scored on its real crops (10 views, logit mean) and on the bench -> outputs/reflect/lin_dino.npz
  --stage j      measures of the hand-made model (analysis/hs_domain.py::feats) on the cleaned crops and on the bench crops
                 -> outputs/reflect/j_feats.npz (the model itself is fitted in analysis/rf_eval.py: it takes a second)
Usage (repo root, env AICUP): python analysis/rf_lin.py --stage feat | fit | j
"""
import argparse, json, os, random, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rf_mask as RM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/reflect")
DD = os.path.join(OUT, "dino")
G9 = ["fh", "fv", "r180", "tx-", "tx+", "ty-", "ty+", "s+", "s-"]
rgb = lambda a: cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_GRAY2RGB)


def luts(n):
    """the brightness remaps of outputs/dino/IR_gt_iron.npz, one per training crop (analysis/dino_feats.py, rng = random.Random(0))"""
    from hs_cls import make_lut
    rng = random.Random(0)
    return [np.clip(make_lut(rng, strength=1.5), 0, 255).astype(np.uint8) for _ in range(n)]


def remap(c, lut):
    o = lut[c]
    o[c <= 8] = 0
    return o


def stage_feat():
    import tta_views as TV
    from dino_feats import Extractor
    os.makedirs(DD, exist_ok=True)
    crop = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))["crop"]
    G, _, _, views = RM.load(os.path.join(OUT, "gt_cut.npz"))
    idx = np.array(sorted(G))
    cl = [RM.clean(crop[i], G[i]) for i in idx]
    L = luts(len(crop))
    ex = Extractor()
    sv = lambda name, f: np.save(os.path.join(DD, name + ".npy"), f)
    np.save(os.path.join(DD, "idx.npy"), idx)
    # check: the stored features come back for untouched rows (other batch layout -> rounding only)
    rs = np.random.RandomState(0).choice(np.setdiff1d(np.arange(len(crop)), idx), 256, replace=False)
    ref = np.load(os.path.join(ROOT, "outputs/plan16/feat/gt/t0.npy"))[rs].astype(np.float32)
    got = ex(lambda k: rgb(crop[rs[k]]), len(rs)).astype(np.float32)
    refi = np.load(os.path.join(ROOT, "outputs/dino/IR_gt_iron.npz"))["feat"][rs].astype(np.float32)
    goti = ex(lambda k: rgb(remap(crop[rs[k]], L[rs[k]])), len(rs)).astype(np.float32)
    chk = dict(t0_max_abs=float(np.abs(ref - got).max()), t0_mean_abs=float(np.abs(ref - got).mean()), iron_max_abs=float(np.abs(refi - goti).max()),
               iron_mean_abs=float(np.abs(refi - goti).mean()), feature_spread=float(ref.std()))
    json.dump(chk, open(os.path.join(DD, "check.json"), "w"), indent=1)
    print("check", chk, flush=True)
    sv("clean_t0", ex(lambda k: rgb(cl[k]), len(idx)))
    for v in TV.FLIP:
        sv("clean_" + v, ex(lambda k: rgb(TV.flip(cl[k], v)), len(idx)))
    for v in RM.GEO:
        sv("clean_" + v, ex(lambda k: rgb(views[v][int(idx[k])]), len(idx)))
    sv("clean_iron", ex(lambda k: rgb(remap(cl[k], L[int(idx[k])])), len(idx)))
    cp = np.load(os.path.join(OUT, "copy.npy"), mmap_mode="r")
    even, odd = np.arange(0, len(cp), 2), np.arange(1, len(cp), 2)
    sv("copy_gray_even", ex(lambda k: rgb(cp[even[k]]), len(even)))
    sv("copy_iron_odd", ex(lambda k: rgb(remap(np.asarray(cp[odd[k]]), L[int(odd[k])])), len(odd)))
    for nm in ("bench_in", "bench_cut"):
        b = np.load(os.path.join(OUT, nm + ".npy"), mmap_mode="r")
        sv(nm, ex(lambda k: rgb(b[k]), len(b)))
    print("features written", DD, flush=True)


def train_feats(arm, Y):
    """-> X, y, per-view features of the training crops for an arm (S stored, A cleaned, B cleaned + painted copies)"""
    import tta_eval as E
    N = len(Y)
    ld = lambda n: np.load(os.path.join(DD, n + ".npy")).astype(np.float32)
    Dg, Di = E.dload("IR_gt"), E.dload("IR_gt_iron")
    F = {v: E.feat("gt", v) for v in ["t0"] + G9}
    if arm != "S":
        idx = np.load(os.path.join(DD, "idx.npy"))
        Dg[idx], Di[idx] = ld("clean_t0"), ld("clean_iron")
        for v in F:
            F[v][idx] = ld("clean_" + v)
    X, y = [Dg, Di], [Y, Y]
    if arm == "B":
        C = np.zeros_like(Dg)
        C[np.arange(0, N, 2)], C[np.arange(1, N, 2)] = ld("copy_gray_even"), ld("copy_iron_odd")
        X.append(C), y.append(Y)
    return X, y, F


def stage_fit():
    import tta_eval as E
    from dr_bench import load
    D = load()
    Y, Gs = D["y"], D["g"]
    N = len(Y)
    ld = lambda n: np.load(os.path.join(DD, n + ".npy")).astype(np.float32)
    Bi, Bc = ld("bench_in"), ld("bench_cut")
    out = {}
    for arm in ("S", "A", "B"):
        X, y, f = train_feats(arm, Y)
        Lg = {v: np.zeros(N) for v in f}
        b_in, b_cut = np.zeros(N), np.zeros(N)
        for site in D["sites"]:
            tr, te = Gs != site, Gs == site
            P = E.fit_params(np.concatenate([x[tr] for x in X]), np.concatenate([q[tr] for q in y]))
            for v in f:
                Lg[v][te] = E.logit(P, f[v][te])
            b_in[te], b_cut[te] = E.logit(P, Bi[te]), E.logit(P, Bc[te])
            print(arm, site, flush=True)
        out["Dt_" + arm] = E.agg(Lg, G9, "logit")
        out["t0_" + arm], out["bin_" + arm], out["bcut_" + arm] = E.sig(Lg["t0"]), E.sig(b_in), E.sig(b_cut)
    ref = np.load(os.path.join(ROOT, "outputs/plan16/gt_variants.npz"))["G9_logit"].astype(np.float64)
    out["check_S_max_abs"] = float(np.abs(out["Dt_S"] - ref).max())
    np.savez(os.path.join(OUT, "lin_dino.npz"), **out)
    print("stored recipe reproduced: largest difference to the stored held-out DINOv3 scores", out["check_S_max_abs"], flush=True)


def _feats(a):
    import hs_domain as hd
    return hd.feats((a, "orig"))


def stage_j():
    import hs_domain as hd
    from multiprocessing import Pool
    z = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))
    crop, nb = z["crop"], z["nb"]
    G = RM.load(os.path.join(OUT, "gt_cut.npz"))[0]
    Fo = hd.extract("gt", ["orig"])[0]["orig"]
    res = {}
    hd._C, hd._N = crop, nb
    some = np.arange(0, len(crop), 97)
    res["check_max_abs"] = float(np.abs(np.stack([hd.feats((int(i), "orig")) for i in some]) - Fo[some]).max())      # the stored measures come back
    cl = crop.copy()
    for i, g in G.items():
        cl[i][g] = 0
    hd._C = cl
    Fc = Fo.copy()
    for i in G:
        Fc[i] = hd.feats((i, "orig"))
    res["clean"] = Fc
    for nm in ("bench_in", "bench_cut"):
        hd._C = np.load(os.path.join(OUT, nm + ".npy"))
        with Pool(12) as p:                                                              # fork: the workers see hd._C / hd._N
            res[nm] = np.stack(p.map(_feats, range(len(crop)), chunksize=256))
        print(nm, "done", flush=True)
    np.savez(os.path.join(OUT, "j_feats.npz"), **res)
    print("stored measures reproduced: largest difference", res["check_max_abs"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["feat", "fit", "j"], required=True)
    a = ap.parse_args()
    dict(feat=stage_feat, fit=stage_fit, j=stage_j)[a.stage]()
