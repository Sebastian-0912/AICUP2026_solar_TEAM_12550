"""Cheap tests of plan/11 on stored features (no network training): every site held out once, scored with analysis/dr_bench.py.

  emb     B2.2  frozen DINOv3 [CLS, mean patch]: raw / centred on the other panels of the image / both           (linear head)
  patch   B2.3  how the 14x14 patch features are pooled: mean, max, thermal-guided, difference to the same position on
                the other panels of the image                                                                       (linear head)
  hand    B2.1 / B3  hand-made measurements one change at a time (logistic regression, C=0.1, balanced)
  crop    B7    gap + strip computed on three crops of the true panel: upright box, polygon-masked, straightened
  colour  B5    train images coloured with the recovered test palette, saved as JPEG, converted back to gray
  probe   B2.0  what a frozen embedding encodes: site, panel size, brightness; cross-site neighbours of hotspots
Outputs: outputs/domain_representation/cpu_<name>.{md,json} (+ oof_<name>.npz with the held-out scores)
Usage (repo root, env AICUP): python analysis/dr_cpu.py emb|patch|hand|crop|colour|probe
"""
import collections, json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hs_domain as hd
from dr_bench import OUT, ROOT, baselines, evaluate, load, table

D = load()
Y, G, IMG, SITES = D["y"], D["g"], D["img"], D["sites"]
BY = collections.defaultdict(list)
for _i, _k in enumerate(IMG):
    BY[_k].append(_i)


def loso(X, fit):
    """fit(Xtr, ytr) -> predict function. Returns one held-out score per row."""
    s = np.full(len(Y), np.nan)
    for site in SITES:
        te = G == site
        s[te] = fit(X[~te], Y[~te])(X[te])
    return s


def lin(X, y):
    from dino_cls import fit
    return fit(X.astype(np.float32), y)


def lr(X, y):
    m = hd.make_model("lr").fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


def report(name, title, rows, scores, note=""):
    txt = [f"## {title}", "", note, "", table(rows, extra=["AP_G01", "AP_G02", "AP_G03", "AP_G04"]), ""]
    print("\n".join(txt), flush=True)
    open(os.path.join(OUT, f"cpu_{name}.md"), "w").write("\n".join(txt))
    json.dump({k: r for k, r in rows}, open(os.path.join(OUT, f"cpu_{name}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, f"oof_{name}.npz"), **{k.replace("/", "_"): v.astype(np.float32) for k, v in scores.items()})


def others(F, how="mean"):
    """reference of every panel = mean / median of the OTHER panels of its image (the panel itself if it is alone)"""
    R = np.empty_like(F)
    for ids in BY.values():
        a = F[ids]
        if len(ids) == 1:
            R[ids] = a
        elif how == "mean":
            R[ids] = (a.sum(0, keepdims=True) - a) / (len(ids) - 1)
        else:
            med = np.median(a, 0, keepdims=True)                   # median of all panels (leave-one-out median is ~ the same for n > 3)
            R[ids] = med if len(ids) > 3 else (a.sum(0, keepdims=True) - a) / (len(ids) - 1)
    return R


def run_emb():
    from emb_io import dino
    f = dino("IR_gt")
    F = np.concatenate([f["cls"], f["pmean"]], 1)
    Rm, Rd = others(F, "mean"), others(F, "median")
    alone = np.array([len(BY[k]) == 1 for k in IMG], np.float32)[:, None]
    V = {"R0 raw": F, "R1 centred (mean of the others)": F - Rm, "R2 centred (median)": F - Rd,
         "R3 raw + centred (mean)": np.concatenate([F, F - Rm], 1), "R3m raw + centred (median)": np.concatenate([F, F - Rd], 1),
         "R4 R3 + context numbers": np.concatenate([F, F - Rm, alone, np.log1p(np.array([len(BY[k]) for k in IMG], np.float32))[:, None],
                                                    np.linalg.norm(F - Rm, axis=1, keepdims=True)], 1)}
    S = {k: loso(v, lin) for k, v in V.items()}
    report("emb", "B2.2 frozen DINOv3 embedding: raw, centred, both [held-out, 12 sites]", [(k, evaluate(v)) for k, v in S.items()], S,
           "Linear head on [CLS, mean patch] (2,048 numbers), no augmented copies. The P0 DINOv3 baseline is R3 trained with brightness-shifted copies.")


def thermal_map():
    """(N, 196) abnormality per patch: spot above the local background in units of the image's noise, averaged on the 14x14 grid"""
    from dr_train import noise_scale
    out = np.zeros((len(Y), 196), np.float32)
    for i in range(len(Y)):
        c, nb = D["crop"][i], D["nb"][i]
        vis = (c > 8).astype(np.float32)
        cf = c.astype(np.float32)
        _, s = noise_scale(nb)
        bg = cv2.blur(cf * vis, (25, 25)) / np.maximum(cv2.blur(vis, (25, 25)), 1e-3)
        out[i] = cv2.resize(np.clip((cf - bg) / s, 0, 15) * vis, (14, 14), interpolation=cv2.INTER_AREA).ravel()
    return out


def run_patch():
    from emb_io import dino
    cls = dino("IR_gt")["cls"]
    P = np.load(os.path.join(ROOT, "outputs/emb/IR_gt/dino_patch64.npy"), mmap_mode="r")
    P = np.asarray(P, dtype=np.float32)                            # (N, 196, 64): 14x14 patches, 64 PCA components
    r = thermal_map()
    Q = np.empty_like(P)                                           # difference to the same patch position on the other panels
    for ids in BY.values():
        a = P[ids]
        Q[ids] = a - ((a.sum(0, keepdims=True) - a) / (len(ids) - 1) if len(ids) > 1 else a)

    def soft(beta, T):
        w = np.exp(beta * (r - r.max(1, keepdims=True)))
        w /= w.sum(1, keepdims=True)
        return (w[:, :, None] * T).sum(1)
    qn = np.linalg.norm(Q, axis=2)
    top = np.argsort(-qn, 1)[:, :5]
    V = {"P0 CLS + mean patch": np.concatenate([cls, P.mean(1)], 1),
         "P1 CLS + max patch (per component)": np.concatenate([cls, P.max(1)], 1),
         "P2 CLS + thermal-guided, beta 0.5": np.concatenate([cls, soft(0.5, P)], 1),
         "P2 CLS + thermal-guided, beta 2": np.concatenate([cls, soft(2.0, P)], 1),
         "P3 CLS + neighbour-difference, 5 most different patches": np.concatenate([cls, np.take_along_axis(Q, top[:, :, None], 1).mean(1), qn.max(1, keepdims=True)], 1),
         "P3 CLS + neighbour-difference, thermal-guided beta 2": np.concatenate([cls, soft(2.0, Q)], 1),
         "P4 CLS + mean + thermal-guided + neighbour-difference": np.concatenate([cls, P.mean(1), soft(2.0, P), soft(2.0, Q)], 1),
         "patches only: thermal-guided beta 2 (no CLS)": soft(2.0, P),
         "patches only: neighbour-difference thermal-guided (no CLS)": soft(2.0, Q)}
    S = {k: loso(v, lin) for k, v in V.items()}
    report("patch", "B2.3 pooling of the DINOv3 patch features [held-out, 12 sites]", [(k, evaluate(v)) for k, v in S.items()], S,
           "Linear head. Patch features are the stored 64 PCA components of each of the 14x14 patches (a 96x96 crop: one patch = 6.9 x 6.9 crop pixels). "
           "Thermal-guided = patches weighted by softmax(beta x spot height above the local background, in noise units). "
           "Neighbour-difference = patch minus the same patch position averaged over the other panels of the image.")


_C2 = None


def feats2(i):
    """extra measurements of one crop: [raw strip, detrended gap (raw), detrended gap (squared), hot share after detrending, plane range]"""
    c0 = _C2[i]
    V = cv2.erode((c0 > 8).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
    if V.sum() < 300:
        V = c0 > 8
    if V.sum() < 50:
        return np.zeros(5, np.float32)
    c = c0.astype(np.float32)
    Vf = V.astype(np.float32)
    cnt = Vf.sum(0)
    pc = ((c - np.median(c[V])) * Vf).sum(0) / np.maximum(cnt, 1)
    strip_raw = hd.strips(pc, cnt > 20)[0]
    yy, xx = np.nonzero(V)
    A = np.stack([xx, yy, np.ones(len(xx))], 1).astype(np.float32)
    out = [strip_raw]
    for img in (c, c * c / 255):
        v = img[V]
        co = np.linalg.lstsq(A, v, rcond=None)[0]
        res = v - A @ co
        p99 = np.percentile(res, 99)
        out.append(p99 - np.median(res))
        if img is not c:
            out += [float((res > 0.5 * p99).mean()) if p99 > 0 else 0.0, float(np.ptp(A @ co))]
    return np.asarray(out, np.float32)


def extra_feats(crops, tag):
    global _C2
    path = os.path.join(OUT, f"feat2_{tag}.npy")
    if os.path.exists(path):
        return np.load(path)
    from multiprocessing import Pool
    _C2 = crops
    with Pool(24) as p:
        F2 = np.stack(p.map(feats2, range(len(crops)), chunksize=256))
    np.save(path, F2)
    return F2


def zscore(v, noise, meta=None):
    """robust z-score among the panels of the same image (same formula as hs_domain.add_z)"""
    z = np.zeros(len(v), np.float32)
    for ids in BY.values():
        a = v[ids]
        med = np.median(a)
        z[ids] = (a - med) / (np.median(np.abs(a - med)) * 1.4826 + 0.5 * np.median(noise[ids]) + 0.5)
    return np.clip(z, -20, 60)


def run_hand():
    Fg, Mg = hd.extract("gt", ["orig"])
    F = Fg["orig"]
    X, names = hd.add_z(F, Mg)
    raw = lambda n: F[:, hd.NAMES.index(n)]
    z = lambda n: X[:, names.index(n)]
    noise = raw("noise")
    F2 = extra_feats(D["crop"], "gt")
    strip_raw, dgap_raw, dgap, dshare, prange = F2.T
    col = lambda *a: np.stack(a, 1)
    V = {"A raw gap": col(raw("gap_raw")),
         "B raw gap + raw strip": col(raw("gap_raw"), strip_raw),
         "C squared gap + squared strip, not normalised": col(raw("gap"), raw("strip_c_hi")),
         "D gap_z + strip_z (current features)": col(z("gap_z"), z("strip_c_hi_z")),
         "D0 gap_z only": col(z("gap_z")),
         "E C + D (absolute + relative)": col(raw("gap"), raw("strip_c_hi"), z("gap_z"), z("strip_c_hi_z")),
         "F D + residual strip_z": col(z("gap_z"), z("strip_c_hi_z"), z("rstrip_c_z")),
         "G D + peak_z": col(z("gap_z"), z("strip_c_hi_z"), z("peak_z")),
         "H D + detrended gap_z": col(z("gap_z"), z("strip_c_hi_z"), zscore(dgap, noise)),
         "H2 detrended gap_z + strip_z (detrended replaces gap)": col(zscore(dgap, noise), z("strip_c_hi_z")),
         "I D + hot share + number of hot cells": col(z("gap_z"), z("strip_c_hi_z"), raw("share"), raw("n_hot")),
         "J D + image noise level": col(z("gap_z"), z("strip_c_hi_z"), np.log1p(noise)),
         "K D + detrended gap_z + peak_z + hot share": col(z("gap_z"), z("strip_c_hi_z"), zscore(dgap, noise), z("peak_z"), raw("share")),
         "M E + image noise level (absolute + relative + context)": col(raw("gap"), raw("strip_c_hi"), z("gap_z"), z("strip_c_hi_z"), np.log1p(noise)),
         "N K + image noise level + absolute gap and strip": col(z("gap_z"), z("strip_c_hi_z"), zscore(dgap, noise), z("peak_z"), raw("share"), np.log1p(noise),
                                                                  raw("gap"), raw("strip_c_hi")),
         "L all 20 measurements": X[:, [i for i, n in enumerate(names) if n not in ("gap_raw_z",)]]}
    S = {k: loso(v, lr) for k, v in V.items()}
    report("hand", "B2.1 / B3 hand-made measurements, one change at a time [held-out, 12 sites]", [(k, evaluate(v)) for k, v in S.items()], S,
           "Logistic regression (C = 0.1, balanced classes), trained without the brightness-shifted copies that the P0 model used. "
           "_z = compared with the other panels of the same image. Detrended = after removing a fitted brightness plane.")


def poly_crops(kind, S=96):
    """crops of every labelled panel from the true polygon: 'mask' (pixels outside the polygon black) or 'rect' (four corners
    straightened to an upright rectangle; panels without a usable quadrilateral fall back to 'mask'). Same rows as gt.npz."""
    import failure_analysis as fa
    from hs_crops import build, crop
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
    rng = np.random.default_rng(0)
    crops, nbs, nfall = [], [], 0
    for k in sorted(gt):
        gray = cv2.imread(os.path.join(ROOT, "data/train/IR/image", k.split("/")[1] + ".jpg"), cv2.IMREAD_GRAYSCALE)
        cs = []
        for o in gt[k]:
            p = np.array(o["points"], np.float32)
            box = (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
            if crop(gray, box, S) is None:                         # same rows dropped as in hs_crops.py
                continue
            m = np.zeros_like(gray)
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255)
            q = cv2.approxPolyDP(p.reshape(-1, 1, 2), 0.02 * cv2.arcLength(p.reshape(-1, 1, 2), True), True).reshape(-1, 2)
            if kind == "rect" and len(q) == 4 and cv2.contourArea(q) > 30:
                q = q[np.argsort(np.arctan2(q[:, 1] - q[:, 1].mean(), q[:, 0] - q[:, 0].mean()))]       # clockwise from top-left-ish
                q = np.roll(q, -int(np.argmin(q.sum(1))), 0)
                w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
                h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
                dst = np.array([[0, 0], [S, 0], [S, S], [0, S]], np.float32) if h >= w else np.array([[S, 0], [S, S], [0, S], [0, 0]], np.float32)
                c = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(q.astype(np.float32), dst), (S, S), flags=cv2.INTER_AREA)
            else:
                nfall += kind == "rect"
                c = crop(np.where(m > 0, gray, 0).astype(np.uint8), box, S)
            cs.append(c)
        for i in range(len(cs)):
            oth = [cs[j] for j in range(len(cs)) if j != i]
            if len(oth) > 30:
                oth = [oth[j] for j in rng.choice(len(oth), 30, replace=False)]
            crops.append(cs[i])
            nbs.append(np.median(np.stack(oth), 0).astype(np.uint8) if oth else cs[i])
    assert len(crops) == len(Y), (len(crops), len(Y))
    return np.stack(crops), np.stack(nbs), int(nfall)


def gap_strip(crops, nbs):
    """gap_z, strip_z of hs_domain for another set of crops (same rows)"""
    from multiprocessing import Pool
    hd._C, hd._N = crops, nbs
    with Pool(24) as p:
        F = np.stack(p.map(hd.feats, [(i, "orig") for i in range(len(crops))], chunksize=256))
    X, names = hd.add_z(F, D["meta"])
    return X[:, [names.index("gap_z"), names.index("strip_c_hi_z")]], F


def run_crop():
    import csv
    tilt = {r["image"]: float(r["tilt_img"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/analysis/rotation/tilt.csv"))) if r["set"] == "train" and r["mod"] == "IR"}
    tl = np.array([tilt[s] for s in D["stem"]])
    Xb, _ = gap_strip(D["crop"], D["nb"])
    rows, S, extra = [], {}, []
    sets = {"box (upright box of the true polygon)": Xb}
    for kind, name in (("mask", "polygon-masked"), ("rect", "straightened (four corners)")):
        c, n, nf = poly_crops(kind)
        np.savez_compressed(os.path.join(OUT, f"crops_{kind}.npz"), crop=c, nb=n)
        sets[name] = gap_strip(c, n)[0]
        extra.append(f"{name}: {nf} panels fell back to the masked crop" if kind == "rect" else "")
    for name, X in sets.items():
        S[f"retrained on {name}"] = loso(X, lr)
    for name, X in list(sets.items())[1:]:
        s = np.full(len(Y), np.nan)
        for site in SITES:
            te = G == site
            s[te] = lr(Xb[~te], Y[~te])(X[te])
        S[f"box-trained model applied to {name}"] = s
    rows = [(k, evaluate(v)) for k, v in S.items()]
    for lo, hi in ((0, 3), (3, 10), (10, 91)):
        m = (tl >= lo) & (tl < hi)
        for k in list(S)[:3]:
            sc = np.where(m, S[k], np.nan)
            r = evaluate(sc)
            rows.append((f"tilt {lo}-{hi} deg ({int(m.sum())} panels, {int(Y[m].sum())} hotspots): {k}", r))
    report("crop", "B7 crop geometry for gap + strip, true polygons [held-out, 12 sites]", rows, S,
           "Same model (gap_z + strip_z, logistic regression), three crops of the same true panels. " + " ".join(e for e in extra if e))


def run_colour():
    """train images -> palette colours -> JPEG -> gray, then crops and hand-made scores"""
    import failure_analysis as fa
    from hs_crops import crop
    lut = np.load(os.path.join(ROOT, "outputs/p0/audit/palette_lut.npy"))
    lum = lut @ np.array([0.299, 0.587, 0.114], np.float32)
    _, first = np.unique(np.round(lum, 2), return_index=True)
    pal = lut[np.sort(first)]                                      # palette colours ordered by luminance (RGB)
    idx = np.round(np.arange(256) / 255 * (len(pal) - 1)).astype(int)
    rgb_of = pal[idx].astype(np.uint8)                             # gray level -> palette colour (spacing along the palette unknown)
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
    rng = np.random.default_rng(0)
    crops, nbs = [], []
    for k in sorted(gt):
        gray = cv2.imread(os.path.join(ROOT, "data/train/IR/image", k.split("/")[1] + ".jpg"), cv2.IMREAD_GRAYSCALE)
        col = rgb_of[gray][:, :, ::-1].copy()
        col[gray <= 8] = 0
        ok, buf = cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 90])
        g2 = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
        cs = []
        for o in gt[k]:
            p = np.array(o["points"], np.float32)
            box = (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
            if crop(gray, box, 96) is None:
                continue
            c = crop(g2, box, 96)
            cs.append(c if c is not None else np.zeros((96, 96), np.uint8))
        for i in range(len(cs)):
            oth = [cs[j] for j in range(len(cs)) if j != i]
            if len(oth) > 30:
                oth = [oth[j] for j in rng.choice(len(oth), 30, replace=False)]
            crops.append(cs[i])
            nbs.append(np.median(np.stack(oth), 0).astype(np.uint8) if oth else cs[i])
    assert len(crops) == len(Y)
    crops, nbs = np.stack(crops), np.stack(nbs)
    np.savez_compressed(os.path.join(OUT, "crops_colour.npz"), crop=crops, nb=nbs)
    Xg, Fg = gap_strip(D["crop"], D["nb"])
    Xc, Fc = gap_strip(crops, nbs)
    S = {"gray images, gray-trained model": loso(Xg, lr), "recoloured images, recoloured-trained model": loso(Xc, lr)}
    s = np.full(len(Y), np.nan)
    for site in SITES:
        te = G == site
        s[te] = lr(Xg[~te], Y[~te])(Xc[te])
    S["recoloured images, gray-trained model"] = s
    rows = [(k, evaluate(v)) for k, v in S.items()]
    noise = hd.NAMES.index("noise")
    den = lambda F, X: float(np.median([0.5 * np.median(F[ids, noise]) + 0.5 + np.median(np.abs(F[ids, 1] - np.median(F[ids, 1]))) * 1.4826 for ids in BY.values()]))
    gapd = lambda X: float(np.median([np.sort(X[ids, 0])[-1] - np.sort(X[ids, 0])[-2] for ids in BY.values() if len(ids) > 1 and Y[ids].any()]))
    note = (f"Recolouring: gray level -> recovered test palette (position along the palette proportional to the gray level; the true spacing is unknown) "
            f"-> JPEG quality 90 -> gray. Median gap_z denominator per image: gray {den(Fg, Xg):.1f}, recoloured {den(Fc, Xc):.1f} "
            f"(test: gray images 19.2, false-colour images 47.3). Median 'top panel minus second' gap_z in images with a hotspot: "
            f"gray {gapd(Xg):.2f}, recoloured {gapd(Xc):.2f}.")
    report("colour", "B5 false colour recreated on train images, hand-made model [held-out, 12 sites]", rows, S, note)


def run_probe():
    from emb_io import dino
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score, r2_score
    from sklearn.preprocessing import StandardScaler
    f = dino("IR_gt")
    F = np.concatenate([f["cls"], f["pmean"]], 1)
    E = {"raw [CLS, mean patch]": F, "centred on the other panels of the image": F - others(F, "mean")}
    size = np.log(np.array([np.sqrt((m["box"][2] - m["box"][0]) * (m["box"][3] - m["box"][1])) for m in D["meta"]]))
    bright = np.array([float(c[c > 8].mean()) if (c > 8).any() else 0.0 for c in D["crop"]])
    rng = np.random.default_rng(0)
    sub = np.sort(np.concatenate([rng.choice(np.nonzero(G == s)[0], min(600, int((G == s).sum())), replace=False) for s in SITES]))
    out = {}
    lines = ["## B2.0 what the frozen DINOv3 embedding encodes", "",
             "Probes on a site-balanced sample (at most 600 panels per site) after reducing the embedding to 128 principal components, 5 folds that keep all panels of an image together. "
             "Site probe: logistic regression, balanced accuracy over the 12 known sites (chance 0.083). Size / brightness: ridge regression, R2. "
             "Retrieval: for each hotspot, its 10 nearest panels (cosine, standardised) among panels of OTHER sites; share that are hotspots.", "",
             "| embedding | site, all panels | site, normal panels only | log panel size R2 | brightness R2 | hotspots among the 10 nearest cross-site neighbours | hotspot share of that gallery |", "|---|---|---|---|---|---|---|"]
    from sklearn.decomposition import PCA
    for name, X in E.items():
        Xs = PCA(128, random_state=0).fit_transform(StandardScaler().fit_transform(X[sub]))   # 128 components: keeps the probes fast
        res = []
        for mask in (np.ones(len(sub), bool), ~Y[sub]):
            pr = np.empty(mask.sum(), object)
            for tr, te in GroupKFold(5).split(Xs[mask], G[sub][mask], IMG[sub][mask]):
                pr[te] = LogisticRegression(C=0.1, max_iter=300).fit(Xs[mask][tr], G[sub][mask][tr]).predict(Xs[mask][te])
            res.append(balanced_accuracy_score(G[sub][mask], pr))
        for tgt in (size, bright):
            pr = np.empty(len(sub))
            for tr, te in GroupKFold(5).split(Xs, tgt[sub], IMG[sub]):
                pr[te] = Ridge(10.0).fit(Xs[tr], tgt[sub][tr]).predict(Xs[te])
            res.append(r2_score(tgt[sub], pr))
        Xa = StandardScaler().fit_transform(X)
        Xa /= np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-9
        hits, prev = [], []
        for s in [t for t in SITES if Y[G == t].any()]:
            q, gal = np.nonzero(Y & (G == s))[0], np.nonzero(G != s)[0]
            nn = np.argsort(-(Xa[q] @ Xa[gal].T), 1)[:, :10]
            hits.append(Y[gal][nn].mean(1))
            prev.append(np.full(len(q), Y[gal].mean()))
        res += [float(np.concatenate(hits).mean()), float(np.concatenate(prev).mean())]
        out[name] = res
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in res) + " |")
    print("\n".join(lines))
    open(os.path.join(OUT, "cpu_probe.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(OUT, "cpu_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"emb": run_emb, "patch": run_patch, "hand": run_hand, "crop": run_crop, "colour": run_colour, "probe": run_probe}[sys.argv[1]]()
