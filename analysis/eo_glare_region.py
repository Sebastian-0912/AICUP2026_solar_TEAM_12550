"""EO glare REGIONS (user's clarification, 2026-12-02): a reflection is a bright region inside one EO image that can cover several
modules; a thermal hotspot decision inside such a region is suspect. (analysis/eo_hint.py compared whole modules with the other modules
of the image; this works at pixel level, so a region that covers part of a module, or several modules, is found as such.)

Glare region of an EO image, at quarter resolution (480 x 270):
  V = brightest colour channel, smoothed over about one cell (Gaussian, sigma 6, visible pixels only) so that the white grid lines
  disappear; reference = median of the smoothed V over all visible pixels of the image, spread = robust deviation (MAD);
  glare = smoothed V above reference + max(3 spreads, 40 gray levels); connected regions of at least 150 pixels (about 2,400 at full size).
For every EO module: 'in_glare' = share of its box that lies in a glare region. Thermal panels are mapped onto EO modules as in eo_hint.py.
Training [labels]: in_glare for found hotspots / false alarms of v45's decisions and of the multi-view decisions; veto tables.
Test false colour [no labels]: how many marked panels lie in a glare region; support by the other frames.
Outputs: outputs/eo_hint/glare_region.md, glare_{train,test}.npy, gallery outputs/eo_hint/glare.html (port 8765: /eo_hint/glare.html)
Usage (repo root, env AICUP): python analysis/eo_glare_region.py
"""
import collections, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_register as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/eo_hint")


def glare_mask(path):
    im = cv2.imread(path)
    s = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
    v = s.max(2).astype(np.float32)
    ok = (v > 8).astype(np.float32)
    if ok.sum() < 500:
        return np.zeros((270, 480), bool), 0.0, 0.0
    sm = cv2.GaussianBlur(v * ok, (0, 0), 6) / np.maximum(cv2.GaussianBlur(ok, (0, 0), 6), 1e-3)
    vals = sm[ok > 0]
    ref = float(np.median(vals))
    spread = float(np.median(np.abs(vals - ref)) * 1.4826)
    m = ((sm > ref + max(3 * spread, 40)) & (ok > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 150:
            keep |= lab == i
    return keep, ref, spread


def _image(a):
    cv2.setNumThreads(1)
    path, boxes = a
    m, ref, spread = glare_mask(path)
    out = []
    for x0, y0, x1, y1 in boxes:
        c = m[int(y0 / 4):max(int(np.ceil(y1 / 4)), int(y0 / 4) + 1), int(x0 / 4):max(int(np.ceil(x1 / 4)), int(x0 / 4) + 1)]
        out.append(float(c.mean()) if c.size else 0.0)
    return out, float(m.mean())


def module_glare(split):
    p = os.path.join(OUT, f"glare_{split}.npy")
    rows, stems, img, paths, box, rof = R.setup(split)
    if os.path.exists(p):
        return np.load(p), (rows, stems, img, paths, box, rof)
    with Pool(24) as pool:
        res = pool.map(_image, [(paths[i], box[rof[i]].tolist()) for i in range(len(stems))], chunksize=8)
    g = np.zeros(len(rows), np.float32)
    for i, (vals, _) in enumerate(res):
        g[rof[i]] = vals
    np.save(p, g)
    return g, (rows, stems, img, paths, box, rof)


def main():
    import mv_hotspot as MVH
    import tta_eval as E
    from rc_mae import v45_state
    St = v45_state()
    D, base = St["D"], St["base"]
    Y, G, stem_ir = D["y"], D["g"], D["stem"]
    g_tr, (rows, stems, img, paths, box, rof) = module_glare("train")
    sidx = {s: i for i, s in enumerate(stems)}
    al = MVH.align_train(sorted(set(stem_ir)), {m["stem"]: m["group"] for m in D["meta"]})
    eo_of = np.full(len(Y), -1)
    for k, m in enumerate(D["meta"]):
        ag, a, tx, ty = al[m["stem"]]
        if ag >= 0.85 and m["stem"] in sidx:
            b = m["box"]
            pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
            if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                eo_of[k] = R.hit(pt, box, rof[sidx[m["stem"]]])
    has = eo_of >= 0
    gl = g_tr[np.maximum(eo_of, 0)] * has
    l = np.load(os.path.join(ROOT, "outputs/plan20_multiview/links_train.npz"))
    views = collections.defaultdict(set)
    for i, j in zip(l["i"], l["j"]):
        views[int(i)].add(int(j))
    xm = MVH.averaged(base, views)
    n_img = len(stems)
    with_g = len({img[i] for i in np.nonzero(g_tr > 0)[0]})
    L = ["# EO glare regions and thermal hotspot decisions", "",
         "A glare region = a part of ONE EO image that is much brighter than the rest of that image after the grid lines are smoothed away; it may cover part of a module or several modules.", "",
         "## 1. Training [training data, labels]", "",
         f"EO images with a glare region: {with_g} of {n_img}. Modules with at least 20% of their area in a glare region: {int((g_tr >= .2).sum()):,} of {len(g_tr):,} ({np.mean(g_tr >= .2):.1%}).", "",
         "| thermal panels (mapped onto an EO module) | panels | at least 20% of the module in a glare region | at least 50% |", "|---|---|---|---|"]
    f0 = E.transferred(Y, G, base)
    f1 = E.transferred(Y, G, xm)
    for name, m in (("labelled hotspot", Y & has), ("labelled normal", ~Y & has), ("v45: hotspot found", f0[4] & Y & has), ("v45: FALSE ALARM", f0[4] & ~Y & has),
                    ("multi-view: hotspot found", f1[4] & Y & has), ("multi-view: FALSE ALARM", f1[4] & ~Y & has)):
        L.append(f"| {name} | {int(m.sum()):,} | {int((gl[m] >= .2).sum())} ({np.mean(gl[m] >= .2):.1%}) | {int((gl[m] >= .5).sum())} ({np.mean(gl[m] >= .5):.1%}) |")
    L += ["", "Veto: a hotspot decision is dropped if its EO module lies in a glare region.", "",
          "| share of the module in a glare region | v45 decisions (found 373, false alarms 92, F1 0.821) | multi-view decisions (found 405, false alarms 55, F1 0.896) |", "|---|---|---|"]
    for t in (0.05, 0.2, 0.5, 0.8):
        cells = []
        for f in (f0, f1):
            pred = f[4]
            veto = has & (gl >= t)
            p2 = pred & ~veto
            tp, fp, fn = int((p2 & Y).sum()), int((p2 & ~Y).sum()), int((~p2 & Y).sum())
            cells.append(f"−{int((pred & ~Y & veto).sum())} false alarms, −{int((pred & Y & veto).sum())} hotspots, F1 {2 * tp / (2 * tp + fp + fn):.3f}")
        L.append(f"| at least {t:.0%} | {cells[0]} | {cells[1]} |")
    fa = f0[4] & ~Y & has
    L += ["", "v45's false alarms in a glare region (at least 20%), by site: " + ", ".join(f"{g} {int((fa & (G == g) & (gl >= .2)).sum())} of {int((fa & (G == g)).sum())}" for g in sorted(set(G[fa]))) + ".",
          "Found hotspots in a glare region (at least 20%), by site: " + ", ".join(f"{g} {int((f0[4] & Y & has & (G == g) & (gl >= .2)).sum())} of {int((f0[4] & Y & has & (G == g)).sum())}" for g in sorted(set(G[Y]))) + ".", ""]
    # ---- test false colour
    s = St["s"]
    col, is_hs, is_panel, mk = s["colour"], s["is_hs"], s["is_panel"], St["mark"]
    g_te, (rt, st_t, img_t, paths_t, box_t, rof_t) = module_glare("test")
    eo_t = np.load(os.path.join(ROOT, "outputs/xmodal/eo_of.npy"))
    hast = col & (eo_t >= 0)
    glt = g_te[np.maximum(eo_t, 0)] * hast
    hot = is_hs | (is_panel & mk)
    fc_imgs = np.unique(img_t[np.maximum(eo_t, 0)][hast])
    L += ["## 2. False-colour test shots [test, no labels]", "",
          f"EO images of the false-colour shots with a glare region: {sum(bool((g_te[rof_t[i]] > 0).any()) for i in fc_imgs)} of {len(fc_imgs)}.", "",
          "| false-colour panels | panels | at least 20% of the module in a glare region | at least 50% |", "|---|---|---|---|"]
    for name, m in (("hotspots from the detector", is_hs & hast), ("added by our scores", is_panel & mk & hast), ("not marked", ~hot & hast)):
        L.append(f"| {name} | {int(m.sum()):,} | {int((glt[m] >= .2).sum())} ({np.mean(glt[m] >= .2):.1%}) | {int((glt[m] >= .5).sum())} ({np.mean(glt[m] >= .5):.1%}) |")
    lp = os.path.join(ROOT, "outputs/plan20_multiview/links_test.npz")
    if os.path.exists(lp):
        lt = np.load(lp)
        vt = collections.defaultdict(set)
        for i, j in zip(lt["i"], lt["j"]):
            vt[int(i)].add(int(j))
        ids = [i for i in np.nonzero(hot & hast)[0] if i in vt]
        a_ = [np.mean([hot[j] for j in vt[i]]) for i in ids if glt[i] >= .2]
        b_ = [np.mean([hot[j] for j in vt[i]]) for i in ids if glt[i] < .2]
        L += ["", f"Marked panels with other views: the other frames also mark the panel in {np.mean(a_) if a_ else float('nan'):.0%} of the cases when it lies in a glare region ({len(a_)} panels), "
              f"in {np.mean(b_):.0%} when it does not ({len(b_)} panels).", ""]
    open(os.path.join(OUT, "glare_region.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    # ---- gallery: whole EO images with the glare region and the decisions
    os.makedirs(os.path.join(OUT, "gr"), exist_ok=True)
    H = ["<!doctype html><meta charset='utf-8'><title>EO glare regions</title><style>body{background:#111;color:#ddd;font:14px sans-serif;margin:12px}img{width:100%;display:block}"
         ".g{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}.c{background:#1c1c1c;padding:4px}.t{font-size:12px;padding:3px 0}h3{margin:22px 0 6px;border-top:1px solid #444;padding-top:10px}</style>",
         "<h2>Glare regions in the EO image and the thermal hotspot decisions on its modules</h2>",
         "<p><b style='color:#ff0'>yellow outline</b> = glare region · <b style='color:#f55'>red box</b> = module of a thermal FALSE ALARM (training) or of a hotspot mark (test) · "
         "<b style='color:#5d5'>green box</b> = module of a labelled hotspot that we find (training).</p>"]

    def draw(path, mods, name):
        im = cv2.imread(path)
        m, _, _ = glare_mask(path)
        cs, _ = cv2.findContours(cv2.resize(m.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cs, -1, (0, 255, 255), 4)
        for b, colr in mods:
            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), colr, 4)
        cv2.imwrite(os.path.join(OUT, "gr", name), cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    per = collections.defaultdict(list)
    for k in np.nonzero(has & f0[4])[0]:
        per[img[eo_of[k]]].append((box[eo_of[k]], (60, 220, 60) if Y[k] else (60, 60, 255), bool(Y[k]), float(gl[k])))
    order = sorted(per, key=lambda i: -sum(g_ >= .2 and not y for _, _, y, g_ in per[i]))
    H.append("<h3>TRAINING: images with a false alarm inside a glare region (first), then images with false alarms outside</h3><div class=g>")
    shown = 0
    for i in order:
        nfa = sum(not y for _, _, y, _ in per[i])
        if nfa == 0 or shown >= 24:
            continue
        draw(paths[i], [(b, c) for b, c, _, _ in per[i]], f"tr_{stems[i]}.jpg")
        H.append(f"<div class=c><a href='gr/tr_{stems[i]}.jpg' target=_blank><img loading=lazy src='gr/tr_{stems[i]}.jpg'></a><div class=t>{stems[i]} · false alarms {nfa}, "
                 f"of them in a glare region {sum(g_ >= .2 and not y for _, _, y, g_ in per[i])} · found hotspots {sum(y for _, _, y, _ in per[i])}</div></div>")
        shown += 1
    H.append("</div><h3>TEST false colour: images whose hotspot marks lie in a glare region</h3><div class=g>")
    pt = collections.defaultdict(list)
    for k in np.nonzero(hot & hast)[0]:
        pt[img_t[eo_t[k]]].append((box_t[eo_t[k]], float(glt[k])))
    shown = 0
    for i in sorted(pt, key=lambda i: -sum(g_ >= .2 for _, g_ in pt[i])):
        if sum(g_ >= .2 for _, g_ in pt[i]) == 0 or shown >= 16:
            break
        draw(paths_t[i], [(b, (60, 60, 255)) for b, _ in pt[i]], f"te_{st_t[i]}.jpg")
        H.append(f"<div class=c><a href='gr/te_{st_t[i]}.jpg' target=_blank><img loading=lazy src='gr/te_{st_t[i]}.jpg'></a><div class=t>{st_t[i]} · hotspot marks {len(pt[i])}, "
                 f"of them in a glare region {sum(g_ >= .2 for _, g_ in pt[i])}</div></div>")
        shown += 1
    H.append("</div>")
    open(os.path.join(OUT, "glare.html"), "w").write("\n".join(H))


if __name__ == "__main__":
    main()
