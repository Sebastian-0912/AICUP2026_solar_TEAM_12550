"""Does the EO (colour) picture of a panel tell whether a thermal hotspot is real? (user's idea, 2026-12-02: sunlight reflected by the
glass makes a block of the thermal image bright although nothing is hot; the EO picture should show that reflection)

Every thermal panel is mapped onto the EO module it covers (training: analysis/mv_hotspot.py align_train; false-colour test shots:
outputs/xmodal/eo_of.npy). From the 160 x 160 EO crop of that module (outputs/crops/EO):
  glare      share of the visible pixels that are nearly saturated and colourless (V >= 245, saturation <= 0.15)
  top        mean of the brightest 5% of the pixels minus the median (gray levels of V): a bright patch that is not saturated
  bright_z   brightness of the module against the other modules of its EO image (robust z-score of the median V)
  dark       share of the visible pixels much darker than the module's median (V < 0.6 x median): shadow, dirt, a dark blob
  match      does the bright part of the THERMAL crop sit where the bright part of the EO crop sits? correlation of the two crops at
             24 x 24, the better of the two 180-degree orientations
Training [labels]: the measures for labelled hotspots and normal panels, and for the decisions of v45's four-score mean on held-out sites
(found hotspots, missed hotspots, false alarms, correct rejections); can an EO measure tell a false alarm from a found hotspot?
Also: thermal hotspots on modules that are labelled crack in EO.
Test false colour [no labels]: the same measures for v45's marks, by group, and for marks that the other frames of the same panel
support or do not support (outputs/plan20_multiview/links_test.npz).
Outputs: outputs/eo_hint/eo_hint.md, feat_{train,test}.npz, index.html (thermal crop next to the EO crop; port 8765: /eo_hint/)
Usage (repo root, env AICUP): python analysis/eo_hint.py
"""
import collections, json, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_register as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/eo_hint")
EOC = os.path.join(ROOT, "outputs/crops/EO")
NAMES = ["glare", "top", "dark", "medV"]


def eo_feat(path):
    cv2.setNumThreads(1)
    im = cv2.imread(os.path.join(EOC, path))
    v = im.max(2).astype(np.float32)
    mn = im.min(2).astype(np.float32)
    ok = v > 8
    if ok.sum() < 200:
        return (0.0, 0.0, 0.0, 0.0), np.zeros((24, 24), np.float32)
    sat = (v - mn) / np.maximum(v, 1)
    vv = v[ok]
    med = float(np.median(vv))
    k = max(10, len(vv) // 20)
    f = (float(((v >= 245) & (sat <= 0.15) & ok).sum() / ok.sum()), float(np.sort(vv)[-k:].mean() - med), float(((v < 0.6 * med) & ok).sum() / ok.sum()), med)
    return f, cv2.resize(np.where(ok, v, med), (24, 24), interpolation=cv2.INTER_AREA)


def feats(rows, tag):
    p = os.path.join(OUT, f"feat_{tag}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return z["f"], z["small"]
    with Pool(24) as pool:
        res = pool.map(eo_feat, [r["path"] for r in rows], chunksize=64)
    f, small = np.array([r[0] for r in res], np.float32), np.stack([r[1] for r in res])
    np.savez_compressed(p, f=f, small=small)
    return f, small


def zin(v, img):
    out = np.zeros(len(v))
    for i in np.unique(img):
        m = img == i
        if m.sum() >= 4:
            med = np.median(v[m])
            out[m] = (v[m] - med) / (np.median(np.abs(v[m] - med)) * 1.4826 + 3.0)
    return out


def match(ir_crop, eo_small):
    """correlation between the thermal crop and the EO crop (both portrait), better of the two 180-degree orientations"""
    a = cv2.resize(ir_crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    ok = a > 8
    if ok.sum() < 100:
        return 0.0
    best = -1.0
    for b in (eo_small, eo_small[::-1, ::-1]):
        x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
        d = np.sqrt((x * x).sum() * (y * y).sum())
        best = max(best, float((x * y).sum() / d) if d > 0 else 0.0)
    return best


def auc(y, s):
    from dr_bench import auc as A
    return A(np.asarray(y, bool), np.asarray(s, float))


def table(L, groups, F, keys, head):
    L += [head, "", "| group | panels | " + " | ".join(keys.values()) + " |", "|---|---|" + "---|" * len(keys)]
    for name, m in groups:
        if m.sum() == 0:
            continue
        cells = []
        for k in keys:
            v = F[k][m]
            cells.append(f"{np.mean(v >= 0.02):.1%}" if k == "glare" else f"{np.mean(v >= 0.05):.1%}" if k == "dark" else f"{np.median(v):.2f}" if k in ("match", "bright_z") else f"{np.median(v):.0f}")
        L.append(f"| {name} | {int(m.sum()):,} | " + " | ".join(cells) + " |")
    L.append("")


def main():
    os.makedirs(os.path.join(OUT, "g"), exist_ok=True)
    import mv_hotspot as MVH
    import tta_eval as E
    from rc_mae import v45_state
    St = v45_state()
    D, base = St["D"], St["base"]
    Y, G, stem_ir = D["y"], D["g"], D["stem"]
    keys = {"glare": "glare on at least 2% of the module", "top": "bright patch: top 5% minus median (median)", "bright_z": "brightness against the other modules (median z)",
            "dark": "dark area on at least 5% of the module", "match": "thermal bright part sits where the EO bright part sits (median correlation)"}
    # ---------------- training
    rows, stems, img, paths, box, rof = R.setup("train")
    sidx = {s: i for i, s in enumerate(stems)}
    site_of = {m["stem"]: m["group"] for m in D["meta"]}
    al = MVH.align_train(sorted(set(stem_ir)), site_of)
    eo_of = np.full(len(Y), -1)
    for k, m in enumerate(D["meta"]):
        ag, a, tx, ty = al[m["stem"]]
        if ag >= 0.85 and m["stem"] in sidx:
            b = m["box"]
            pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
            if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                eo_of[k] = R.hit(pt, box, rof[sidx[m["stem"]]])
    f, small = feats(rows, "train")
    bz = zin(f[:, 3], img)
    has = eo_of >= 0
    e = np.maximum(eo_of, 0)
    F = {"glare": f[e, 0], "top": f[e, 1], "dark": f[e, 2], "bright_z": bz[e], "match": np.array([match(D["crop"][k], small[e[k]]) if has[k] else 0.0 for k in range(len(Y))])}
    eo_crack = np.array([rows[i]["label"] == "crack" for i in e]) & has
    _, _, _, _, pred = E.transferred(Y, G, base)
    L = ["# Does the EO picture of a panel tell whether a thermal hotspot is real?", "",
         "Idea (user): sunlight reflected by the glass gives a bright block in the thermal image although nothing is hot; the EO picture should show the reflection.", "",
         "## 1. Training panels [training data, labels]", "",
         f"Thermal panels mapped onto an EO module: {int(has.sum()):,} of {len(Y):,}; labelled hotspots among them: {int((Y & has).sum())} of {int(Y.sum())}.", ""]
    grp = [("labelled hotspot", Y & has), ("labelled normal", ~Y & has), ("v45 decision: hotspot found", pred & Y & has), ("v45 decision: hotspot missed", ~pred & Y & has),
           ("v45 decision: FALSE ALARM", pred & ~Y & has), ("v45 decision: normal, not marked", ~pred & ~Y & has)]
    table(L, grp, F, keys, "EO measures by group:")
    L += ["Can one EO measure separate the groups? (AUC: 0.5 = no information, 1.0 = perfect; below 0.5 = the measure is LOWER in the first group)", "",
          "| EO measure | hotspot against normal | false alarm against correct rejection (among normal panels) | false alarm against found hotspot (among v45's marks) |", "|---|---|---|---|"]
    for k, nm in keys.items():
        m1, m2, m3 = has, has & ~Y, has & pred
        L.append(f"| {nm.split(':')[0]} | {auc(Y[m1], F[k][m1]):.2f} | {auc(pred[m2], F[k][m2]):.2f} | {auc(~Y[m3], F[k][m3]):.2f} |")
    L += ["", "By site, share of panels with EO glare on at least 2% of the module:", "", "| site | hotspots | normal panels | v45 false alarms |", "|---|---|---|---|"]
    for g in sorted(set(G)):
        m = has & (G == g)
        if m.sum():
            fm = lambda q: f"{np.mean(F['glare'][q] >= 0.02):.1%} of {int(q.sum())}" if q.sum() else "–"
            L.append(f"| {g} | {fm(m & Y)} | {fm(m & ~Y)} | {fm(m & pred & ~Y)} |")
    L += ["", f"Thermal hotspots and EO cracks: {int((eo_crack & Y).sum())} of the {int((Y & has).sum())} mapped hotspots sit on a module labelled crack in EO; "
          f"{int((eo_crack & Y).sum())} of the {int(eo_crack.sum())} mapped panels on a crack module are labelled hotspot "
          f"(normal panels on a non-crack module labelled hotspot: {np.mean(Y[has & ~eo_crack]):.2%}).", ""]
    # ---------------- test, false colour
    s = St["s"]
    dom, col, is_hs, is_panel, mk, x4 = s["dom"], s["colour"], s["is_hs"], s["is_panel"], St["mark"], St["x4"]
    eo_t = np.load(os.path.join(ROOT, "outputs/xmodal/eo_of.npy"))
    rows_t, stems_t, img_t, _, _, _ = R.setup("test")
    ft, small_t = feats(rows_t, "test")
    bzt = zin(ft[:, 3], img_t)
    zt = dict(crop=np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))["crop"])     # read once: an .npz member is unpacked again on every access
    hast = col & (eo_t >= 0)
    et = np.maximum(eo_t, 0)
    Ft = {"glare": ft[et, 0], "top": ft[et, 1], "dark": ft[et, 2], "bright_z": bzt[et], "match": np.array([match(zt["crop"][k], small_t[et[k]]) if hast[k] else 0.0 for k in range(len(col))])}
    hot = is_hs | (is_panel & mk)
    ad = np.nonzero(col & is_panel & mk)[0]
    ad = ad[np.argsort(-x4[ad])]
    thirds = np.array_split(ad, 3)
    mask = lambda ids: np.isin(np.arange(len(col)), ids) & hast
    un = np.nonzero(col & is_panel & ~mk)[0]
    un = un[np.argsort(-x4[un])]
    L += ["## 2. False-colour test panels [test, no labels]", "", f"False-colour panels mapped onto an EO module: {int(hast.sum()):,} of {int(col.sum()):,}.", ""]
    grp = [("hotspots from the detector", col & is_hs & hast)] + [(f"added by our scores, {n} third", mask(t)) for n, t in zip(("highest", "middle", "lowest"), thirds)] + \
          [("not marked, the next 422", mask(un[:422])), ("not marked, all others", mask(un[422:]))]
    table(L, grp, Ft, keys, "EO measures by group of v45's decisions:")
    lp = os.path.join(ROOT, "outputs/plan20_multiview/links_test.npz")
    if os.path.exists(lp):
        l = np.load(lp)
        views = collections.defaultdict(set)
        for i, j in zip(l["i"], l["j"]):
            views[int(i)].add(int(j))
        sup = np.full(len(col), np.nan)
        for i, v in views.items():
            sup[i] = np.mean([hot[j] for j in v])
        m_ = hot & hast & ~np.isnan(sup)
        grp = [("marked, supported by ALL other frames", m_ & (sup == 1)), ("marked, supported by some", m_ & (sup > 0) & (sup < 1)), ("marked, supported by NO other frame", m_ & (sup == 0))]
        table(L, grp, Ft, keys, "Marks of v45 by whether the other frames of the same panel also mark it (a reflection should move between frames):")
    open(os.path.join(OUT, "eo_hint.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    # ---------------- gallery: thermal crop next to the EO crop
    rs = np.random.RandomState(0)

    def pair(ir, eo_path, name):
        a = cv2.cvtColor(cv2.resize(ir, (160, 160), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(OUT, "g", name), np.hstack([a, cv2.imread(os.path.join(EOC, eo_path))]))
    H = ["<!doctype html><meta charset='utf-8'><title>Thermal panel next to its EO module</title><style>body{background:#111;color:#ddd;font:14px sans-serif;margin:12px}img{width:100%;display:block}"
         ".g{display:grid;grid-template-columns:repeat(6,1fr);gap:8px}.c{background:#1c1c1c;padding:3px}.t{font-size:11px;padding:2px 0}h3{margin:22px 0 6px;border-top:1px solid #444;padding-top:10px}</style>",
         "<h2>Thermal panel (left, gray) next to the EO picture of the same module (right)</h2>",
         "<p>Both are turned upright; one of them may be turned by 180 degrees against the other. Under each pair: image, glare share of the EO module, and how well the bright parts coincide.</p>"]
    sets = [("TRAIN: labelled hotspots found by v45", np.nonzero(pred & Y & has)[0], "tr"), ("TRAIN: FALSE ALARMS of v45 (labelled normal)", np.nonzero(pred & ~Y & has)[0], "tr"),
            ("TRAIN: hotspots with the most EO glare", np.nonzero(Y & has)[0][np.argsort(-F["glare"][Y & has])[:24]], "tr"),
            ("TRAIN: normal panels with the most EO glare", np.nonzero(~Y & has)[0][np.argsort(-F["glare"][~Y & has])[:24]], "tr")]
    if os.path.exists(lp):
        sets += [("TEST false colour: marked, supported by NO other frame", np.nonzero(m_ & (sup == 0))[0], "te"), ("TEST false colour: marked, supported by ALL other frames", np.nonzero(m_ & (sup == 1))[0], "te")]
    sets += [("TEST false colour: marked panels with the most EO glare", np.nonzero(hot & hast)[0][np.argsort(-Ft["glare"][hot & hast])[:24]], "te")]
    for title, ids, sp in sets:
        ids = np.array(ids)
        pick = ids if len(ids) <= 24 else ids[rs.permutation(len(ids))[:24]] if "most" not in title else ids[:24]
        H.append(f"<h3>{title} — {len(ids)} panels, {len(pick)} shown</h3><div class=g>")
        for k in pick:
            name = f"{sp}_{k}.jpg"
            if sp == "tr":
                pair(D["crop"][k], rows[eo_of[k]]["path"], name)
                cap = f"{D['meta'][k]['stem'][6:]} · glare {F['glare'][k]:.1%} · match {F['match'][k]:.2f}"
            else:
                pair(zt["crop"][k], rows_t[eo_t[k]]["path"], name)
                cap = f"{os.path.basename(dom[k]['key'])[5:8]} · glare {Ft['glare'][k]:.1%} · match {Ft['match'][k]:.2f}"
            H.append(f"<div class=c><img loading=lazy src='g/{name}'><div class=t>{cap}</div></div>")
        H.append("</div>")
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(H))


if __name__ == "__main__":
    main()
