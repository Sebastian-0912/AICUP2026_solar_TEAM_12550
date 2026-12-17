"""Inverse Ironbow lookup for the false-colour IR test images (doc/ironbow_palette_inversion_2026-11-30.md), boxes held fixed.

Today a false-colour image is turned into gray with the luminance formula (BT.601, baseline/tools/ir_gray.py). The 200 false-colour
test images match FLIR's Ironbow palette, so the luminance Y of a pixel can be mapped back to its position on the palette
("display intensity" I, what a gray image of the same scene would show). The table is built from FLIR's published sample image
only (its measured colour values are in cache/ironbow_ramp.npy; the image itself is not redistributed), following the recipe of the document:
  ramp   = median BGR of columns 622..632 for rows 32..422, rows reversed (cold -> hot), 391 colours with I evenly spaced on 0..255
  Y(I)   = isotonic fit of the BT.601 luminance of the ramp
  inv[Y] = midpoint of the I range of every fitted luminance, linear interpolation in between, clamped outside
The crops are 96 x 96 area-averages of the gray image and the neighbour crop is a per-pixel median, so the table is applied to the
stored crops (a monotone table commutes with the median exactly and with the area average up to its small curvature). Only valid
pixels (> 8) of false-colour rows change and they stay valid (>= 9). Gray images and all boxes are untouched.
  --stage lut     build the table, compare with the document's numbers
  --stage label   [training data] what the luminance formula does to an Ironbow image, simulated on the gray training crops:
                  crops pushed through Y(I) = "current conversion", original crops = "perfect inversion"; DINOv3 and hand-made J
                  rescored with their site-held-out models (ResNet and network E4 keep their stored held-out scores)
  --stage test    [test, no labels] the four scores of the false-colour boxes recomputed on the inverted crops with the saved
                  weights; the v16 rule applied; candidate file
Outputs: outputs/ironbow/ lut.npz, lut.md, label.md, test.md, test_scores.npz; outputs/crops/IR/{gt_ironbow_fwd,test_ironbow}.npz
  --stage tta     [test, no labels] the same on top of v29 (DINOv3 averaged over 10 views, plan/16); needs --stage test and plan/16's outputs
Usage (repo root, env AICUP): python analysis/ironbow.py --stage lut | label | test | tta
"""
import argparse, json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/ironbow")
CROPS = os.path.join(ROOT, "outputs/crops/IR")
W601 = np.array([0.114, 0.587, 0.299])                                                 # BGR order


def build_lut(path):
    """-> inv (256,) luminance -> display intensity; fwd (256,) display intensity -> luminance; ramp info"""
    from sklearn.isotonic import IsotonicRegression
    ramp = np.load(path)[::-1]                                                           # (391, 3) BGR, cold -> hot: colour values measured on FLIR's sample image
    I = np.linspace(0, 255, len(ramp))
    Y = ramp @ W601
    Yf = IsotonicRegression(increasing=True).fit_transform(I, Y)
    u = np.unique(Yf)
    mid = np.array([(I[Yf == v].min() + I[Yf == v].max()) / 2 for v in u])
    inv = np.interp(np.arange(256), u, mid)                                            # clamps outside [u.min(), u.max()]
    fwd = np.interp(np.arange(256), I, Yf)
    a, b = np.polyfit(Y, I, 1)
    return inv, fwd, dict(n=len(ramp), y_min=float(Yf.min()), y_max=float(Yf.max()), affine_a=float(a), affine_b=float(b), cold_bgr=ramp[0].tolist(), hot_bgr=ramp[-1].tolist())


def lut():
    p = os.path.join(OUT, "lut.npz")
    if not os.path.exists(p):
        inv, fwd, info = build_lut(os.path.join(ROOT, "cache/ironbow_ramp.npy"))
        np.savez(p, inv=inv, fwd=fwd, info=json.dumps(info))
    z = np.load(p)
    return z["inv"], z["fwd"], json.loads(str(z["info"]))


def remap(c, table):
    """table applied to the valid pixels of uint8 crops (any shape); the background (<= 8) stays, valid pixels stay valid"""
    out = c.copy()
    v = c > 8
    out[v] = np.clip(np.rint(table[c[v]]), 9, 255).astype(np.uint8)
    return out


def load_set(name):
    z = np.load(os.path.join(CROPS, name + ".npz"))
    return z["crop"], z["nb"], json.loads(str(z["meta"]))


def save_set(name, crop, nb, meta):
    p = os.path.join(CROPS, name + ".npz")
    if not os.path.exists(p):
        np.savez(p, crop=crop, nb=nb, meta=json.dumps(meta, ensure_ascii=False))
    return p


def dino_feats(crops):
    from dino_feats import Extractor
    return Extractor()(lambda i: cv2.cvtColor(crops[i], cv2.COLOR_GRAY2RGB), len(crops)).astype(np.float32)


def stage_lut():
    inv, fwd, info = lut()
    c, _, _ = load_set("gt")
    h = np.bincount(c[c > 8].ravel(), minlength=256).astype(np.float64)
    g = np.arange(256)
    w = h / h.sum()
    back = np.interp(fwd, g, inv)                                                      # inverse applied to the unrounded luminance
    aff = np.clip(info["affine_a"] * fwd + info["affine_b"], 0, 255)
    L = ["# Inverse Ironbow table built from FLIR's sample image", "",
         f"Ramp: {info['n']} colours, luminance {info['y_min']:.1f} to {info['y_max']:.1f}. Straight-line approximation of the table: I = {info['affine_a']:.5f} x Y {info['affine_b']:+.5f} "
         "(document: 1.03661 x Y - 2.15604).", "",
         "Error on the gray values of the training crops (weighted by how often each gray value occurs among valid pixels; no JPEG step):", "",
         "| what the pipeline would see for a pixel of true gray value g | mean absolute error in gray values | document (48 rendered train images) |", "|---|---|---|",
         f"| luminance of its Ironbow colour (current conversion) | {(w * np.abs(fwd - g)).sum():.2f} | 4.06 |",
         f"| straight-line correction | {(w * np.abs(aff - g)).sum():.2f} | 0.92 |",
         f"| inverse table | {(w * np.abs(back - g)).sum():.2f} | 0.41 |", "",
         "Table at a few luminance values (Y -> I): " + ", ".join(f"{y} -> {inv[y]:.1f}" for y in (20, 60, 100, 140, 180, 220, 250)) + ".",
         f"A step of 20 luminance levels becomes {np.diff(inv[60:241:20]).min():.1f} to {np.diff(inv[60:241:20]).max():.1f} levels of display intensity between Y = 60 and 240.", ""]
    open(os.path.join(OUT, "lut.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def stage_label():
    import torch
    import hs_domain as hd
    import sub_build as sb
    import tta_eval as E
    from dr_bench import ap as avg_prec, evaluate, load
    inv, fwd, _ = lut()
    D = load()
    Y, G = D["y"], D["g"]
    s = sb.scores()
    c, nb, meta = load_set("gt")
    cf, nf = remap(c, fwd), remap(nb, fwd)
    save_set("gt_ironbow_fwd", cf, nf, meta)
    cb, nbb = remap(cf, inv), remap(nf, inv)                                           # and back: what the inverse table recovers after 8-bit rounding
    save_set("gt_ironbow_back", cb, nbb, meta)
    # DINOv3
    Dg, Di = E.dload("IR_gt"), E.dload("IR_gt_iron")
    F = {"current conversion (luminance)": dino_feats(cf), "inverse table": dino_feats(cb)}
    # hand-made J
    X0 = hd.add_z(hd.extract("gt", ["orig"])[0]["orig"], meta)
    names = X0[1]
    jcols = lambda F_: np.stack([hd.add_z(F_, meta)[0][:, names.index("gap_z")], hd.add_z(F_, meta)[0][:, names.index("strip_c_hi_z")], np.log1p(F_[:, hd.NAMES.index("noise")])], 1)
    Fo = hd.extract("gt", ["orig"])[0]["orig"]
    XJ = {"original": jcols(Fo), "current conversion (luminance)": jcols(hd.extract("gt_ironbow_fwd", ["orig"])[0]["orig"]), "inverse table": jcols(hd.extract("gt_ironbow_back", ["orig"])[0]["orig"])}
    d = {k: np.zeros(len(Y)) for k in F}
    j = {k: np.zeros(len(Y)) for k in XJ}
    for site in D["sites"]:
        tr, te = G != site, G == site
        P = E.fit_params(np.concatenate([Dg[tr], Di[tr]]), np.concatenate([Y[tr], Y[tr]]))
        for k in F:
            d[k][te] = E.sig(E.logit(P, F[k][te]))
        m = hd.make_model("lr").fit(XJ["original"][tr], Y[tr])
        for k in XJ:
            j[k][te] = m.predict_proba(XJ[k][te])[:, 1]
    d["original"] = s["D"]
    assert np.abs(j["original"] - s["J"]).max() < 1e-5
    R, E4 = s["R"], s["E4"]
    L = ["# What the luminance formula does to an Ironbow image, simulated on the gray training crops [training data, every site held out]", "",
         "'original' = the gray training crops. 'current conversion' = the crops as the pipeline would see them if the image had been false colour (gray value -> luminance of its Ironbow colour). "
         "'inverse table' = the current conversion mapped back with the inverse table (8-bit rounding included). ResNet and network E4 keep their stored held-out scores in the four-score mean.", "",
         "| input | score | mean absolute change of the score | 99% | decisions that flip at 0.5 | AP (12 sites) | G01 | G02 | G03 | G04 |", "|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for nm, sc in (("DINOv3", d), ("hand-made J", j)):
        for k in ("original", "current conversion (luminance)", "inverse table"):
            e = evaluate(sc[k])
            ch = np.abs(sc[k] - sc["original"])
            L.append(f"| {k} | {nm} | {ch.mean():.4f} | {np.quantile(ch, .99):.3f} | {int(((sc[k] >= .5) != (sc['original'] >= .5)).sum()):,} | {e['AP']:.3f} | " + " | ".join(f"{e[f'AP_G0{i}']:.3f}" for i in (1, 2, 3, 4)) + " |")
            res[f"{nm} {k}"] = dict(AP=e["AP"], change=float(ch.mean()))
    L += ["", "| input | four-score mean: AP | best F1 (upper bound) | transferred F1 | found / false alarms / missed | panels at or above 0.18 | of the hotspots at or above 0.18 |", "|---|---|---|---|---|---|---|"]
    for k in ("original", "current conversion (luminance)", "inverse table"):
        s4 = (R + d[k] + j[k] + E4) / 4
        e = evaluate(s4)
        f1t, tp, fp, fn, _ = E.transferred(Y, G, s4)
        L.append(f"| {k} | {e['AP']:.4f} | {e['F1_best']:.3f} | {f1t:.3f} | {tp} / {fp} / {fn} | {int((s4 >= .18).sum()):,} | {int((s4[Y] >= .18).sum())} of {int(Y.sum())} |")
        res[f"four {k}"] = dict(AP=e["AP"], F1_best=e["F1_best"], f1t=f1t, tp=tp, fp=fp, fn=fn)
    L.append("")
    open(os.path.join(OUT, "label.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(OUT, "label.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "label_scores.npz"), **{"dino_" + k.split()[0]: v.astype(np.float32) for k, v in d.items()}, **{"j_" + k.split()[0]: v.astype(np.float32) for k, v in j.items()})
    print("\n".join(L))


def stage_test():
    import torch
    import dr_train
    import hs_cls
    import hs_domain as hd
    import sub_build as sb
    import tta_eval as E
    from dr_bench import load
    inv, _, _ = lut()
    Y = load()["y"]
    s = sb.scores()
    colour, is_hs, is_panel, img = s["colour"], s["is_hs"], s["is_panel"], s["img"]
    c, nb, meta = load_set("test")
    assert all(m["key"] == d_["key"] and m["idx"] == d_["idx"] for m, d_ in zip(meta, s["dom"]))
    c2, nb2 = c.copy(), nb.copy()
    c2[colour], nb2[colour] = remap(c[colour], inv), remap(nb[colour], inv)
    save_set("test_ironbow", c2, nb2, meta)
    fc = np.nonzero(colour)[0]
    new = {k: s[k].copy() for k in ("r", "d", "j", "e4")}
    chk = {}
    # ResNet
    model = hs_cls.Net().cuda()
    model.load_state_dict(torch.load(os.path.join(hs_cls.OUT, "hs_all.pt"), map_location="cuda"))
    with torch.no_grad():
        chk["ResNet"] = float(np.abs(hs_cls.predict(model, c[fc[:2000]], nb[fc[:2000]]) - s["r"][fc[:2000]]).max())
        new["r"][fc] = hs_cls.predict(model, c2[fc], nb2[fc])
    # network E4 (three seeds)
    cfg = dict(dr_train.BASE, **dr_train.EXPS["E4"])
    side = np.zeros((len(c), len(dr_train.PHYS)), np.float32)
    old, cur = [], []
    for k in (0, 1, 2):
        m = dr_train.Net(5, False).cuda()
        m.load_state_dict(torch.load(os.path.join(dr_train.OUT, "runs/E4", f"all_s{k}.pt"), map_location="cuda"))
        with torch.no_grad():
            old.append(dr_train.predict(m, dict(crop=c, nb=nb, y=np.zeros(len(c), bool)), fc[:2000], cfg, side)[0])
            cur.append(dr_train.predict(m, dict(crop=c2, nb=nb2, y=np.zeros(len(c), bool)), fc, cfg, side)[0])
    chk["network E4"] = float(np.abs(np.mean(old, 0) - s["e4"][fc[:2000]]).max())
    new["e4"][fc] = np.mean(cur, 0)
    # DINOv3
    Dg, Di = E.dload("IR_gt"), E.dload("IR_gt_iron")
    P = E.fit_params(np.concatenate([Dg, Di]), np.concatenate([Y, Y]))
    chk["DINOv3"] = float(np.abs(E.sig(E.logit(P, E.dload("IR_test"))) - s["d"]).max())
    new["d"][fc] = E.sig(E.logit(P, dino_feats(c2[fc])))
    # hand-made J (z-scores inside every image)
    Fg, Mg = hd.extract("gt", ["orig"])
    Xg, names = hd.add_z(Fg["orig"], Mg)
    col = lambda F_, M_: np.stack([hd.add_z(F_, M_)[0][:, names.index("gap_z")], hd.add_z(F_, M_)[0][:, names.index("strip_c_hi_z")], np.log1p(F_[:, hd.NAMES.index("noise")])], 1)
    mj = hd.make_model("lr").fit(col(Fg["orig"], Mg), Y)
    Ft, Mt = hd.extract("test_ironbow", ["orig"])
    jn = mj.predict_proba(col(Ft["orig"], Mt))[:, 1]
    chk["hand-made J (gray rows, new crop set)"] = float(np.abs(jn[~colour] - s["j"][~colour]).max())
    new["j"][fc] = jn[fc]
    m16, t3, t4, te4 = sb.v16_mark()
    te3n = (new["r"] + new["d"] + new["j"]) / 3
    te4n = (3 * te3n + new["e4"]) / 4
    m = (te3n >= t3) | (te4n >= t4) | (colour & (te4n >= sb.FC_THR))
    hot16, hot = is_hs | (is_panel & m16), is_hs | (is_panel & m)
    fcp = is_panel & colour
    idx = np.nonzero(fcp)[0]
    mm = m.copy()
    mm[fcp] = False
    mm[idx[np.argsort(-te4n[idx], kind="stable")[:int((m16 & fcp).sum())]]] = True
    hotm = is_hs | (is_panel & mm)
    L = ["# Inverse Ironbow table on the false-colour test boxes [test, no labels: counts only]", "",
         "Boxes, outlines, gray images and thresholds as v16. Only the pixel values of the false-colour crops change before the four scores are computed with the saved weights.",
         "Check of the scoring path on the unchanged crops (largest difference to the stored scores): " + ", ".join(f"{k} {v:.6f}" for k, v in chk.items()) + ".", "",
         f"Gray value of the valid pixels of the false-colour crops: mean {c[colour][c[colour] > 8].mean():.1f} -> {c2[colour][c2[colour] > 8].mean():.1f}; "
         f"mean absolute change {np.abs(c2[colour].astype(int) - c[colour].astype(int))[c[colour] > 8].mean():.2f} gray values.", "",
         "| score on the 16,364 false-colour boxes | mean: before -> after | mean absolute change | 99% | boxes at 0.5 or more: before -> after | decisions that flip at 0.5 |", "|---|---|---|---|---|---|"]
    for k, nm in (("r", "ResNet"), ("d", "DINOv3"), ("j", "hand-made J"), ("e4", "network E4")):
        a, b = s[k][colour], new[k][colour]
        L.append(f"| {nm} | {a.mean():.4f} -> {b.mean():.4f} | {np.abs(b - a).mean():.4f} | {np.quantile(np.abs(b - a), .99):.3f} | {int((a >= .5).sum()):,} -> {int((b >= .5).sum()):,} | {int(((a >= .5) != (b >= .5)).sum()):,} |")
    a, b = te4[colour], te4n[colour]
    L += [f"| four-score mean | {a.mean():.4f} -> {b.mean():.4f} | {np.abs(b - a).mean():.4f} | {np.quantile(np.abs(b - a), .99):.3f} | at 0.18 or more: {int((a >= .18).sum()):,} -> {int((b >= .18).sum()):,} | at 0.18: {int(((a >= .18) != (b >= .18)).sum()):,} |", "",
          "| | v16 | inverse table, same thresholds (0.18) | inverse table, same number of false-colour boxes as v16 |", "|---|---|---|---|",
          f"| hotspots: gray / false colour | {int((hot16 & ~colour).sum())} / {int((hot16 & colour).sum())} | {int((hot & ~colour).sum())} / {int((hot & colour).sum())} | {int((hotm & ~colour).sum())} / {int((hotm & colour).sum())} |",
          f"| false colour: added / removed against v16 | | {int((hot & ~hot16).sum())} / {int((hot16 & ~hot).sum())} | {int((hotm & ~hot16).sum())} / {int((hot16 & ~hotm).sum())} |",
          f"| most hotspots in one image | {int(np.bincount(img[hot16]).max())} | {int(np.bincount(img[hot]).max())} | {int(np.bincount(img[hotm]).max())} |", ""]
    for hh, ver, name in ((hot, "v30", "20261130_v30_v16-ironbow-inverse-falsecolour.json"), (hotm, "v31", "20261130_v31_v16-ironbow-inverse-falsecolour-count-matched.json")):
        sub = sb.build(hh & is_panel)
        n = sb.counts(sub)
        dst = sb.write(sub, name, os.path.join(ROOT, "outputs", ver))
        L.append(f"File `{os.path.basename(dst)}`: {sum(n.values()):,} objects (panel {n['solar_panel']:,} / hotspot {n['hotspot']:,} / crack {n['crack']}).")
    L.append("")
    open(os.path.join(OUT, "test.md"), "w").write("\n".join(L) + "\n")
    np.savez_compressed(os.path.join(OUT, "test_scores.npz"), **{k: v.astype(np.float32) for k, v in new.items()}, te4=te4n.astype(np.float32))
    print("\n".join(L))


def stage_tta():
    """v29 (DINOv3 = mean logit of 10 views, plan/16 G9) with the inverse table applied to every view of the false-colour crops, and the
    other three scores from --stage test. Gray rows: exactly v29. False colour: the same number of panels as v16, ranked by the new mean."""
    import sub_build as sb
    import tta_eval as E
    import tta_views as V
    from dino_feats import Extractor
    from dr_bench import load
    inv, _, _ = lut()
    Y = load()["y"]
    s = sb.scores()
    colour, is_hs, is_panel, img = s["colour"], s["is_hs"], s["is_panel"], s["img"]
    c, nb, meta = load_set("test")
    fc = np.nonzero(colour)[0]
    views = E.POST["G9"]
    G, fall = V.geo_crops(c[fc], [meta[i] for i in fc], ["t0"] + [v for v in views if v in V.GEO])
    assert (G["t0"] == c[fc]).all()
    ex = Extractor()
    rgb = lambda a: cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    d = os.path.join(OUT, "feat_test_fc")
    os.makedirs(d, exist_ok=True)
    chk = float(np.abs(ex(lambda i: rgb(G["s+"][i]), len(fc)).astype(np.float32) - E.feat("test", "s+")[fc]).max())   # same path as plan/16, unconverted
    F = {}
    for v in ["t0"] + views:
        f = os.path.join(d, v + ".npy")
        if not os.path.exists(f):
            if v in G:                                                                  # stored crop or re-made crop, converted
                src = remap(G[v], inv)
            else:                                                                       # flips of the converted stored crop
                base = remap(c[fc], inv)
                src = np.stack([V.flip(base[i], v) for i in range(len(fc))])
            np.save(f, ex(lambda i: rgb(src[i]), len(fc)))
        F[v] = np.load(f).astype(np.float32)
        print("view", v, "done", flush=True)
    Dg, Di = E.dload("IR_gt"), E.dload("IR_gt_iron")
    P = E.fit_params(np.concatenate([Dg, Di]), np.concatenate([Y, Y]))
    T = np.load(os.path.join(OUT, "test_scores.npz"))
    t0_chk = float(np.abs(E.sig(E.logit(P, F["t0"])) - T["d"][fc]).max())               # converted stored crop: must equal --stage test
    dn = np.load(os.path.join(ROOT, "outputs/plan16/test_scores_G9_logit.npz"))["dino_tta"].astype(np.float64)   # gray rows: v29
    d29 = dn.copy()
    dn[fc] = E.sig(np.mean([E.logit(P, F[v]) for v in ["t0"] + views], 0))
    d_oof = np.load(os.path.join(ROOT, "outputs/plan16/gt_variants.npz"))["G9_logit"].astype(np.float64)
    r, j, e4 = T["r"].astype(np.float64), T["j"].astype(np.float64), T["e4"].astype(np.float64)
    m16 = sb.v16_mark()[0]
    fcp = is_panel & colour
    idx = np.nonzero(fcp)[0]

    def matched(m, x4):
        m = m.copy()
        m[fcp] = False
        m[idx[np.argsort(-x4[idx], kind="stable")[:int((m16 & fcp).sum())]]] = True
        return is_hs | (is_panel & m)
    m, a3, a4, x4 = sb.rule_marks(s["R"], d_oof, s["J"], s["E4"], r, dn, j, e4, colour)
    hot = matched(m, x4)
    m29, _, _, x29 = sb.rule_marks(s["R"], d_oof, s["J"], s["E4"], s["r"], d29, s["j"], s["e4"], colour)
    hot29, hot16 = matched(m29, x29), is_hs | (is_panel & m16)
    diff = lambda a, b: f"{int((a & ~b).sum())} / {int((b & ~a).sum())}"
    L = ["# v29 with the inverse Ironbow table on the false-colour crops [test, no labels: counts only]", "",
         f"Checks: one unconverted view computed on this path against plan 16's stored features: largest difference {chk:.4f}; converted stored crop against --stage test: {t0_chk:.6f}; "
         f"re-made crops that fell back to the stored crop: {fall}.", "",
         f"Thresholds from the held-out train scores (as v29): {a3:.3f} / {a4:.3f}. False colour: the same number of panels as v16, ranked by the new four-score mean.", "",
         "| | v16 | v29 (10 views) | v29 + inverse table |", "|---|---|---|---|",
         f"| hotspots: gray / false colour | {int((hot16 & ~colour).sum())} / {int((hot16 & colour).sum())} | {int((hot29 & ~colour).sum())} / {int((hot29 & colour).sum())} | {int((hot & ~colour).sum())} / {int((hot & colour).sum())} |",
         f"| added / removed against v16 | | {diff(hot29, hot16)} | {diff(hot, hot16)} |",
         f"| added / removed against v29 | | | {diff(hot, hot29)} |",
         f"| DINOv3 score at 0.5 or more on false colour | {int((s['d'][colour] >= .5).sum())} | {int((d29[colour] >= .5).sum())} | {int((dn[colour] >= .5).sum())} |",
         f"| most hotspots in one image | {int(np.bincount(img[hot16]).max())} | {int(np.bincount(img[hot29]).max())} | {int(np.bincount(img[hot]).max())} |", ""]
    sub = sb.build(hot & is_panel)
    n = sb.counts(sub)
    dst = sb.write(sub, "20261130_v32_v16-dino-tta-G9-plus-ironbow-fc-count-matched.json", os.path.join(ROOT, "outputs/v32"))
    L += [f"File `{os.path.basename(dst)}`: {sum(n.values()):,} objects (panel {n['solar_panel']:,} / hotspot {n['hotspot']:,} / crack {n['crack']}).", ""]
    assert sb.text(sb.build(hot29 & is_panel)) == open(os.path.join(ROOT, "submissions/20261130_v29_v16-dino-tta-G9-logit-fc-count-matched.json"), encoding="utf-8").read(), "v29 not reproduced"
    L += ["The same code without the table reproduces the v29 file byte for byte.", ""]
    open(os.path.join(OUT, "tta.md"), "w").write("\n".join(L) + "\n")
    np.savez_compressed(os.path.join(OUT, "tta_scores.npz"), d=dn.astype(np.float32), te4=x4.astype(np.float32))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="lut")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"lut": stage_lut, "label": stage_label, "test": stage_test, "tta": stage_tta}[a.stage]()
