"""Two gaps of the EO reflection measure, found by looking at the false alarms (2026-12-03) [training data, labels, held-out sites].

The reflection measure of v50 / v56 = share of the EO MODULE (detector box, found through the centre of the thermal panel) that lies in a
glare region; a glare region = smoothed brightness more than max(3 spreads, 40 gray levels) above the median of the EO image.
Among the 74 false alarms of v50's rule (analysis/hs_eo_tsne.py, outputs/eo_hint/false_alarms.jpg) two kinds are plain reflections that this
measure does not see:
  (1) broad reflection (site G09): a third of the array is white in EO. The spread of the image is then so large that
      "3 spreads above the median" is above 255, and no glare region is found at all.
  (2) no EO module (site G10, image border): the thermal panel is cut by the border, its centre hits no EO module, so nothing is measured,
      although the EO image shows the sun exactly there.
Measures tested here, all computed on the THERMAL panel's box carried into the EO image (scale + shift of the shot), so no EO module is needed:
  box_std   share of the carried box inside a glare region, same glare definition as v50
  box_cap   the same, but the glare threshold is never above CAP (near white) and never less than 40 above the median: a white area is
            glare even if the image varies a lot
  box_bz    brightness of the carried box against the other carried boxes of the image (robust z, positive part)
Each is given to the hand-made model J in place of / next to the v50 inputs; decision score = four-score mean; every site held out.
Outputs: outputs/eo_hint/glare2.md, glare2_train.npz (the measures per thermal panel)
Usage (repo root, env AICUP): python analysis/eo_glare2.py
"""
import os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/eo_hint")
CAP, MIN_IN = 235.0, 0.25


def masks(path):
    """-> glare mask of v50, glare mask with the capped threshold, smoothed brightness, visible mask (all 270 x 480)"""
    im = path if isinstance(path, np.ndarray) else cv2.imread(path)                     # an image array is accepted too (analysis/rf_synth.py)
    s = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
    v = s.max(2).astype(np.float32)
    ok = (v > 8).astype(np.float32)
    if ok.sum() < 500:
        z = np.zeros((270, 480), bool)
        return z, z, v, z
    sm = cv2.GaussianBlur(v * ok, (0, 0), 6) / np.maximum(cv2.GaussianBlur(ok, (0, 0), 6), 1e-3)
    vals = sm[ok > 0]
    ref = float(np.median(vals))
    spread = float(np.median(np.abs(vals - ref)) * 1.4826)
    t0 = ref + max(3 * spread, 40)
    out = []
    for thr in (t0, max(min(t0, CAP), ref + 40)):
        m = ((sm > thr) & (ok > 0)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros_like(m, bool)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= 150:
                keep |= lab == i
        out.append(keep)
    return out[0], out[1], sm, ok > 0


def _image(a):
    """(EO image path, boxes in EO pixels) -> per box: share in glare (v50 mask), share in glare (capped), median smoothed brightness, valid"""
    cv2.setNumThreads(1)
    path, boxes = a
    m0, m1, sm, ok = masks(path)
    out = []
    for x0, y0, x1, y1 in boxes:
        area = max((x1 - x0) * (y1 - y0), 1.0) / 16
        c = (slice(max(int(y0 / 4), 0), min(int(np.ceil(y1 / 4)), 270)), slice(max(int(x0 / 4), 0), min(int(np.ceil(x1 / 4)), 480)))
        vis = ok[c]
        if vis.size == 0 or vis.sum() < MIN_IN * area:                                   # less than a quarter of the box is on visible EO pixels
            out.append((0.0, 0.0, 0.0, 0.0))
            continue
        out.append((float(m0[c][vis].mean()), float(m1[c][vis].mean()), float(np.median(sm[c][vis])), 1.0))
    return out


def box_measures(paths, boxes_by):
    """paths: {stem: EO image}, boxes_by: {stem: (row indices, boxes in EO pixels)} -> dict of arrays over rows (n = 1 + largest index)"""
    stems = sorted(boxes_by)
    with Pool(24) as pool:
        res = pool.map(_image, [(paths[s], boxes_by[s][1]) for s in stems], chunksize=8)
    n = 1 + max(int(max(boxes_by[s][0])) for s in stems)
    M = np.zeros((n, 4), np.float32)
    grp = np.full(n, -1)
    for gi, (s, r) in enumerate(zip(stems, res)):
        M[boxes_by[s][0]] = r
        grp[boxes_by[s][0]] = gi
    valid = M[:, 3] > 0
    bz = np.zeros(n)
    for gi in range(len(stems)):
        m = (grp == gi) & valid
        if m.sum() >= 4:
            med = np.median(M[m, 2])
            bz[m] = (M[m, 2] - med) / (np.median(np.abs(M[m, 2] - med)) * 1.4826 + 3.0)
    return dict(box_std=M[:, 0] * valid, box_cap=M[:, 1] * valid, box_bz=bz, valid=valid)


def main():
    import ck_register as R
    import eo_glare_region as GR
    import eo_hint as EH
    import hs_domain as hd
    import mv_hotspot as MVH
    import tta_eval as E
    from dr_bench import ap as AP
    from rc_mae import v45_state
    import json
    St = v45_state()
    D, s = St["D"], St["s"]
    Y, G, IMG, stem_ir = D["y"], D["g"], D["img"], D["stem"]
    N = len(Y)
    g_tr, (rows, stems, img, paths, box, rof) = GR.module_glare("train")
    sidx = {x: i for i, x in enumerate(stems)}
    al = MVH.align_train(sorted(set(stem_ir)), {m["stem"]: m["group"] for m in D["meta"]})
    eo_of = np.full(N, -1)
    by = {}
    for k, m in enumerate(D["meta"]):
        ag, a, tx, ty = al[m["stem"]]
        if ag >= 0.85 and m["stem"] in sidx:
            b = m["box"]
            pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
            if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                eo_of[k] = R.hit(pt, box, rof[sidx[m["stem"]]])
            ks, bs = by.setdefault(m["stem"], ([], []))
            ks.append(k)
            bs.append([a * b[0] + tx, a * b[1] + ty, a * b[2] + tx, a * b[3] + ty])
    has = eo_of >= 0
    e = np.maximum(eo_of, 0)
    f, _ = EH.feats(rows, "train")
    bz = EH.zin(f[:, 3].astype(float), img)[e] * has
    gl = g_tr[e] * has
    B = box_measures({st: paths[sidx[st]] for st in by}, by)
    B = {k: np.r_[v, np.zeros(N - len(v), v.dtype)] for k, v in B.items()}
    np.savez(os.path.join(OUT, "glare2_train.npz"), **B)
    valid = B["valid"].astype(bool)
    meta = json.loads(str(np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))["meta"]))
    Fo = hd.extract("gt", ["orig"])[0]["orig"]
    Xz, names = hd.add_z(Fo, meta)
    XJ = np.stack([Xz[:, names.index("gap_z")], Xz[:, names.index("strip_c_hi_z")], np.log1p(Fo[:, hd.NAMES.index("noise")])], 1)
    F = dict(glare=gl, bright_pos=np.maximum(bz, 0), box_std=B["box_std"], box_cap=B["box_cap"], box_bz=np.maximum(B["box_bz"], 0),
             max_cap=np.maximum(gl, B["box_cap"]))
    V = [("v50: glare share of the EO module", ["glare"]), ("v56: + EO module brighter than its neighbours", ["glare", "bright_pos"]),
         ("glare share of the carried box, same glare definition", ["box_std"]),
         ("glare share of the carried box, capped threshold", ["box_cap"]),
         ("carried box, capped + EO module brightness (v56's second input)", ["box_cap", "bright_pos"]),
         ("carried box, capped + brightness of the carried box", ["box_cap", "box_bz"]),
         ("larger of (EO module share, carried box capped) + EO module brightness", ["max_cap", "bright_pos"]),
         ("v56's two inputs + carried box, capped (three EO inputs)", ["glare", "bright_pos", "box_cap"])]
    four = lambda j: (St["R3"] + St["Dt"] + j + s["E4"]) / 4
    X4, W = {}, {}
    for name, ks in V:
        X = np.column_stack([XJ] + [F[k] for k in ks])
        p, w = np.zeros(N), []
        for site in D["sites"]:
            tr, te = G != site, G == site
            m = hd.make_model("lr").fit(X[tr], Y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
            lr = m[-1] if hasattr(m, "__getitem__") else m
            w.append(lr.coef_[0][3:])
        X4[name], W[name] = four(p), np.mean(w, 0)
    r50, r56 = X4[V[0][0]], X4[V[1][0]]
    rs = np.random.RandomState(0)
    rows_img = [np.nonzero(IMG == i)[0] for i in range(IMG.max() + 1)]
    boots = [np.concatenate([rows_img[i] for i in rs.randint(0, len(rows_img), len(rows_img))]) for _ in range(500)]
    p50 = E.transferred(Y, G, r50)[4]
    fa50 = p50 & ~Y
    L = ["# Two gaps of the EO reflection measure [training data, labels, every site held out]", "",
         f"Thermal panels: {N:,}. With an EO module (v50's measure possible): {int(has.sum()):,}. With a carried box on visible EO pixels (new measure possible): {int(valid.sum()):,}; "
         f"hotspots: {int((Y & has).sum())} / {int((Y & valid).sum())} of {int(Y.sum())}.", "",
         "| | panels | v50 measure >= 0.20 | carried box, same definition >= 0.20 | carried box, capped >= 0.20 |", "|---|---|---|---|---|"]
    for name, m in (("labelled hotspot", Y), ("labelled normal", ~Y), ("v50 rule: hotspot found", p50 & Y), ("v50 rule: FALSE ALARM", fa50)):
        L.append(f"| {name} | {int(m.sum()):,} | {int((gl[m] >= .2).sum())} | {int((B['box_std'][m] >= .2).sum())} | {int((B['box_cap'][m] >= .2).sum())} |")
    L += ["", "False alarms of v50's rule with the capped box measure >= 0.20, per site: " +
          ", ".join(f"{g} {int((fa50 & (G == g) & (B['box_cap'] >= .2)).sum())} of {int((fa50 & (G == g)).sum())}" for g in D["sites"] if (fa50 & (G == g)).any()) + ".", "",
          "| EO inputs of the hand-made model | AP (four-score mean) | change against v50 | 90% interval | change against v56 | 90% interval | F1 | found / missed | false alarms | false alarms G09 / G10 / G11 / G12 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, ks in V:
        x = X4[name]
        p = E.transferred(Y, G, x)[4]
        tp, fp, fn = int((p & Y).sum()), int((p & ~Y).sum()), int((~p & Y).sum())
        d0 = np.array([AP(Y[ix], x[ix]) - AP(Y[ix], r50[ix]) for ix in boots])
        d1 = np.array([AP(Y[ix], x[ix]) - AP(Y[ix], r56[ix]) for ix in boots])
        L.append(f"| {name} | {AP(Y, x):.4f} | {AP(Y, x) - AP(Y, r50):+.4f} | {np.quantile(d0, .05):+.4f} .. {np.quantile(d0, .95):+.4f} | {AP(Y, x) - AP(Y, r56):+.4f} | "
                 f"{np.quantile(d1, .05):+.4f} .. {np.quantile(d1, .95):+.4f} | {2 * tp / (2 * tp + fp + fn):.3f} | {tp} / {fn} | {fp} | "
                 + " / ".join(str(int((p & ~Y & (G == g)).sum())) for g in ("G09", "G10", "G11", "G12")) + " |")
    L += ["", "Veto after the decision: a module whose carried box lies at least T in a glare region (capped threshold) is never a hotspot, whichever score marked it.", "",
          "| decisions | T | AP | change against v56 | 90% interval | F1 | found / missed | false alarms | hotspots lost by the veto | false alarms removed |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name in (V[1][0], V[7][0]):
        x0 = X4[name]
        p0 = E.transferred(Y, G, x0)[4]
        for T in (0.2, 0.5):
            veto = B["box_cap"] >= T
            x, p = np.where(veto, 0.0, x0), p0 & ~veto
            tp, fp, fn = int((p & Y).sum()), int((p & ~Y).sum()), int((~p & Y).sum())
            d1 = np.array([AP(Y[ix], x[ix]) - AP(Y[ix], r56[ix]) for ix in boots])
            L.append(f"| {name.split(':')[0] if name.startswith('v56:') else 'three EO inputs'} + veto | {T} | {AP(Y, x):.4f} | {AP(Y, x) - AP(Y, r56):+.4f} | {np.quantile(d1, .05):+.4f} .. {np.quantile(d1, .95):+.4f} | "
                     f"{2 * tp / (2 * tp + fp + fn):.3f} | {tp} / {fn} | {fp} | {int((p0 & Y & veto).sum())} | {int((p0 & ~Y & veto).sum())} |")
    L += ["", f"Labelled hotspots with the capped box measure above 0: {int((Y & (B['box_cap'] > 0)).sum())} of {int(Y.sum())}; highest value among them {B['box_cap'][Y].max():.2f}. "
          f"Normal panels at 0.20 or more: {int((~Y & (B['box_cap'] >= .2)).sum()):,}, per site: " + ", ".join(f"{g} {int((~Y & (G == g) & (B['box_cap'] >= .2)).sum())}" for g in D["sites"] if (~Y & (G == g) & (B['box_cap'] >= .2)).any()) + "."]
    L += ["", "Mean weight of the EO inputs over the 12 fits (negative = speaks against a hotspot):", ""]
    for name, ks in V:
        L.append(f"- {name}: " + ", ".join(f"{k} {w:+.2f}" for k, w in zip(ks, W[name])))
    L += ["", "Per held-out site with hotspots, AP of the four-score mean:", "", "| site | hotspots | " + " | ".join(n.split(":")[0] if n.startswith("v5") else n for n, _ in V) + " |",
          "|---|---|" + "---|" * len(V)]
    for site in D["sites"]:
        te = G == site
        if Y[te].sum() >= 5:
            L.append(f"| {site} | {int(Y[te].sum())} | " + " | ".join(f"{AP(Y[te], X4[n][te]):.3f}" for n, _ in V) + " |")
    open(os.path.join(OUT, "glare2.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
