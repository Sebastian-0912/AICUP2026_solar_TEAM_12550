"""Multi-view hotspots: the same physical panel is photographed in several thermal frames; average its score over the frames.

Idea: a real hotspot stays on its panel in every frame; noise, reflections and an unlucky crop do not repeat. v45 already averages
each score over 10 crops of ONE photo; this averages the four-score mean over the DIFFERENT photos that show the same panel.
Linking two frames A, B of the same site (no label is used anywhere):
  1  the EO frames of the two shots are registered (analysis/ck_register.py: ORB + RANSAC homography, at least 40 inliers, visible
     masks fit with IoU >= 0.85), here without the 40-module limit of the crack rule
  2  a thermal panel is mapped onto the EO module it covers (thermal and EO camera are fixed to each other: x_eo = a x_ir + tx,
     y_eo = a y_ir + ty, found by fitting the thermal mask into the EO mask; per site the most frequent fits are tried on every shot
     and the best is kept, shots below 0.85 mask agreement are not used). Test false-colour shots: the stored mapping of
     analysis/xm_assoc.py (outputs/xmodal/eo_of.npy)
  3  the EO module is carried into frame B by its centre and mapped back to the thermal panel of B that covers that EO module
  4  a frame pair is used only if it links at least 15 panels and the hot-spot measure 'gap' of the linked panels has a rank
     correlation above 0.5 between the two frames (protects against alignments that are off by one panel on a regular array)
Score of a panel = mean of the four-score mean over itself and all linked views.
  --stage train   [training data, labels] links between the frames of every training site; do linked panels carry the same label;
                  the view-averaged four-score mean against v45's on the 12 held-out sites
  --stage test    [test, no labels] the false-colour shots; agreement of v45's decisions between views; candidate file on v45
Declared before the training result: a candidate file is built if the linked panels carry the same label in at least 95% of the
cases where one of them is a hotspot or both are normal, AND the view-averaged mean is not below v45 on the held-out sites (90%
bootstrap interval of the AP difference not entirely below 0, transferred F1 not more than 0.005 lower). 'It works' on training =
interval above 0 and no loss of F1. False colour itself can only be judged by an upload.
Outputs: outputs/plan20_multiview/ align_train.npy, pairs_<split>.npz, links_<split>.npz, train.md, test.md
Usage (repo root, env AICUP): python analysis/mv_hotspot.py --stage train | test
"""
import argparse, collections, glob, json, os, sys, time
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_multiview as MV
import ck_register as R
import roof_match as RM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/plan20_multiview")


def masks(split, st):
    eo = cv2.imread(f"{ROOT}/data/{split}/EO/image/{st}.jpg", cv2.IMREAD_GRAYSCALE)
    ir = cv2.imread(f"{ROOT}/data/{split}/IR/image/{st}.jpg")
    return cv2.resize((eo > 8).astype(np.float32), (480, 270), interpolation=cv2.INTER_AREA), (ir.max(2) > 20).astype(np.float32)


def _free(a_):
    """best scale and shift of the thermal mask inside the EO mask (as analysis/xm_align.py) -> (stem, agreement, a, tx, ty)"""
    cv2.setNumThreads(1)
    split, st = a_
    me, mi = masks(split, st)
    H, W = me.shape
    A = 2 * me - 1
    out, P = None, 200
    Ap = np.zeros((H + 2 * P, W + 2 * P), np.float32)
    Ap[P:P + H, P:P + W] = A
    Op = np.zeros_like(Ap)
    Op[P:P + H, P:P + W] = 1
    for a in np.arange(1.6, 3.4, 0.05):
        k = a / 4
        w, h = int(round(640 * k)), int(round(512 * k))
        Bs = 2 * cv2.resize(mi, (w, h), interpolation=cv2.INTER_AREA) - 1
        num = cv2.matchTemplate(Ap, Bs, cv2.TM_CCORR)
        den = cv2.matchTemplate(Op, np.ones_like(Bs), cv2.TM_CCORR)
        sc = np.where(den >= 0.5 * min(w * h, W * H), num / np.maximum(den, 1), -1)
        y, x = np.unravel_index(np.argmax(sc), sc.shape)
        if out is None or sc[y, x] > out[0]:
            out = (float(sc[y, x]), float(a), float((x - P) * 4), float((y - P) * 4))
    return (st,) + out


def _local(a_):
    """best agreement within +-48 px and scale +-0.1 around a given transform (as analysis/xm_align_modes.py)"""
    cv2.setNumThreads(1)
    split, st, a0, tx0, ty0 = a_
    me, mi = masks(split, st)
    H, W = me.shape
    best = (-1.0, a0, tx0, ty0)
    for a in (a0 - 0.1, a0 - 0.05, a0, a0 + 0.05, a0 + 0.1):
        for tx in np.arange(tx0 - 48, tx0 + 49, 8):
            for ty in np.arange(ty0 - 48, ty0 + 49, 8):
                M = np.float32([[a / 4, 0, tx / 4], [0, a / 4, ty / 4]])
                w = cv2.warpAffine(mi, M, (W, H), flags=cv2.INTER_NEAREST)
                area = cv2.warpAffine(np.ones_like(mi), M, (W, H), flags=cv2.INTER_NEAREST) > 0.5
                if area.sum() < 0.2 * H * W:
                    continue
                sc = float(((w > 0.5) == (me > 0.5))[area].mean())
                if sc > best[0]:
                    best = (sc, float(a), float(tx), float(ty))
    return (st,) + best


def align_train(stems, site_of):
    p = os.path.join(OUT, "align_train.npy")
    if os.path.exists(p):
        return {r[0]: tuple(r[1:]) for r in np.load(p, allow_pickle=True)}
    with Pool(20) as pool:
        free = pool.map(_free, [("train", s) for s in stems], chunksize=4)
    by = collections.defaultdict(list)
    for r in free:
        by[site_of[r[0]]].append(r)
    jobs = []
    for site, rs in by.items():
        good = [r for r in rs if r[1] >= 0.8] or rs
        cnt = collections.Counter((round(r[2] / 0.1) * 0.1, round(r[3] / 32) * 32, round(r[4] / 32) * 32) for r in good)
        for (a, tx, ty), _ in cnt.most_common(3):                                       # the site's most frequent fits
            jobs += [("train", r[0], a, tx, ty) for r in rs]
    with Pool(20) as pool:
        loc = pool.map(_local, jobs, chunksize=4)
    best = {}
    for r in loc:
        if r[0] not in best or r[1] > best[r[0]][0]:
            best[r[0]] = r[1:]
    np.save(p, np.array([(s,) + best[s] for s in stems], dtype=object), allow_pickle=True)
    return best


def register_sets(paths_by_set, tag):
    """all pairs inside each set of EO images -> a, b (indices into the flat list), H"""
    p = os.path.join(OUT, f"pairs_{tag}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return z["a"], z["b"], z["H"]
    A, B, H = [], [], []
    for name, (ids, paths) in paths_by_set.items():
        if len(ids) < 2:
            continue
        with Pool(16) as pool:
            MV._F = pool.map(RM._feat, paths, chunksize=8)
        with Pool(16) as pool:                                                          # forked after _F is set
            res = pool.map(MV._row, range(len(ids)), chunksize=2)
        n = 0
        for a, out in res:
            for b, h, _, _ in out:
                A.append(ids[a]), B.append(ids[b]), H.append(h)
                n += 1
        print(f"{tag} {name}: {len(ids)} images, registered pairs {n:,}", flush=True)
    A, B, H = np.array(A), np.array(B), np.array(H).reshape(-1, 3, 3)
    np.savez_compressed(p, a=A, b=B, H=H)
    return A, B, H


def link(A, B, H, rows_of_shot, eo_of, box, rof, gap):
    """-> views {thermal row: set of thermal rows of the same panel in other frames}, statistics"""
    from scipy.stats import spearmanr
    views, n_pairs, kept, cors = {}, 0, 0, []
    for a, b, h in zip(A, B, H):
        if a not in rows_of_shot or b not in rows_of_shot:
            continue
        L = []
        for x, y, hh in ((a, b, h), (b, a, np.linalg.inv(h))):
            inv = collections.defaultdict(list)
            for j in rows_of_shot[y]:
                if eo_of[j] >= 0:
                    inv[int(eo_of[j])].append(j)
            for k in rows_of_shot[x]:
                e = int(eo_of[k])
                if e < 0:
                    continue
                pt = R.carry(hh, box[e])
                if not (0 <= pt[0] < 1920 and 0 <= pt[1] < 1080):
                    continue
                e2 = R.hit(pt, box, rof[y])
                if e2 >= 0 and len(inv.get(e2, [])) == 1:
                    L.append((k, inv[e2][0]) if x == a else (inv[e2][0], k))
        L = sorted(set(L))
        if len(L) < 15:
            continue
        n_pairs += 1
        ka, kb = np.array(L).T
        r = spearmanr(gap[ka], gap[kb])[0]
        cors.append(r)
        if not (r > 0.5):
            continue
        kept += 1
        for i, j in L:
            views.setdefault(int(i), set()).add(int(j))
            views.setdefault(int(j), set()).add(int(i))
    return views, dict(pairs=n_pairs, kept=kept, cor_median=float(np.nanmedian(cors)) if cors else float("nan"))


def averaged(x, views):
    out = x.copy()
    for i, v in views.items():
        out[i] = np.mean([x[i]] + [x[j] for j in v])
    return out


def stage_train():
    import dr_train as T
    import tta_eval as E
    from dr_bench import ap as AP
    from rc_mae import v45_state
    St = v45_state()
    D, base = St["D"], St["base"]
    Y, G, IMG, stem_ir = D["y"], D["g"], D["img"], D["stem"]
    rows, stems, img, paths, box, rof = R.setup("train")                               # EO modules (labelled boxes)
    sidx = {s: i for i, s in enumerate(stems)}
    site_of = {m["stem"]: m["group"] for m in D["meta"]}
    al = align_train(sorted(set(stem_ir)), site_of)
    eo_of = np.full(len(Y), -1)
    for k, m in enumerate(D["meta"]):
        ag, a, tx, ty = al[m["stem"]]
        if ag < 0.85 or m["stem"] not in sidx:
            continue
        b = m["box"]
        pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
        if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
            eo_of[k] = R.hit(pt, box, rof[sidx[m["stem"]]])
    sets = {}
    for g in sorted(set(G)):
        ids = [sidx[s] for s in sorted({s for s in stem_ir[G == g]}) if s in sidx]
        sets[g] = (ids, [paths[i] for i in ids])
    A, B, H = register_sets(sets, "train")
    rows_of_shot = collections.defaultdict(list)
    for k, s in enumerate(stem_ir):
        if s in sidx:
            rows_of_shot[sidx[s]].append(k)
    gap = T.targets(D)[:, 0].astype(np.float64)
    views, st = link(A, B, H, rows_of_shot, eo_of, box, rof, gap)
    np.savez_compressed(os.path.join(OUT, "links_train.npz"), i=np.array([i for i, v in views.items() for j in v]), j=np.array([j for i, v in views.items() for j in v]))
    ag = np.array([al[s][0] for s in sorted(set(stem_ir))])
    L = ["# Multi-view hotspots on the training sites [training data, labels]", "",
         f"Thermal-to-EO mapping: {int((ag >= .85).sum())} of {len(ag)} shots reach a mask agreement of 0.85; {int((eo_of >= 0).sum()):,} of {len(Y):,} thermal panels are mapped onto an EO module.",
         f"EO frame pairs registered inside a site: {len(A):,}; pairs with at least 15 linked panels: {st['pairs']:,} (median rank correlation of the hot-spot measure between the two frames {st['cor_median']:.2f}); "
         f"kept (correlation above 0.5): {st['kept']:,}.", "",
         "## 1. How many panels are seen again, and do the labels agree", "",
         "| site | panels | seen in another frame | hotspots | hotspots seen in another frame | other views of a hotspot labelled hotspot | other views of a normal panel labelled normal |", "|---|---|---|---|---|---|---|"]
    has = np.zeros(len(Y), bool)
    has[list(views)] = True
    hv = [np.mean([Y[j] for j in views[i]]) for i in views if Y[i]]
    nv = [np.mean([~Y[j] for j in views[i]]) for i in views if not Y[i]]
    for g in sorted(set(G)):
        m = G == g
        h_ = [np.mean([Y[j] for j in views[i]]) for i in views if Y[i] and G[i] == g]
        n_ = [np.mean([~Y[j] for j in views[i]]) for i in views if not Y[i] and G[i] == g]
        L.append(f"| {g} | {int(m.sum()):,} | {int((m & has).sum()):,} | {int((m & Y).sum())} | {len(h_)} | " + (f"{np.mean(h_):.1%}" if h_ else "–") + " | " + (f"{np.mean(n_):.2%}" if n_ else "–") + " |")
    lab_h, lab_n = (float(np.mean(hv)) if hv else float("nan")), (float(np.mean(nv)) if nv else float("nan"))
    L += [f"| all | {len(Y):,} | {int(has.sum()):,} | {int(Y.sum())} | {len(hv)} | " + (f"{lab_h:.1%}" if hv else "–") + " | " + (f"{lab_n:.2%}" if nv else "–") + " |", ""]
    # 2 scores
    from scipy.stats import spearmanr
    I = np.array([(i, j) for i, v in views.items() for j in v if i < j])
    s_ = St["s"]
    if len(I):
        L += ["Agreement of a score between two views of the same panel (rank correlation over " + f"{len(I):,} linked pairs): "
              + ", ".join(f"{n} {spearmanr(a[I[:, 0]], a[I[:, 1]])[0]:.2f}" for n, a in (("four-score mean", base), ("ResNet", St["R3"]), ("DINOv3", St["Dt"]), ("hand-made J", s_["J"]), ("E4", s_["E4"]))) + ".", ""]
    xm = averaged(base, views)
    rs = np.random.RandomState(0)
    rows_img = [np.nonzero(IMG == i)[0] for i in range(IMG.max() + 1)]
    boots = [np.concatenate([rows_img[i] for i in rs.randint(0, len(rows_img), len(rows_img))]) for _ in range(500)]
    f0, f1 = E.transferred(Y, G, base), E.transferred(Y, G, xm)
    d = np.array([AP(Y[ix], xm[ix]) - AP(Y[ix], base[ix]) for ix in boots])
    pos_sites = sorted(set(G[Y]))
    L += ["## 2. The four-score mean averaged over the views of the same panel [every site held out]", "",
          "| score | AP | " + " | ".join(f"AP {g}" for g in pos_sites) + " | transferred F1 | hotspots found / missed | false alarms |", "|---|---|" + "---|" * (len(pos_sites) + 3)]
    for name, x, f in (("v45: every frame on its own", base, f0), ("averaged over the views", xm, f1)):
        L.append(f"| {name} | {AP(Y, x):.4f} | " + " | ".join(f"{AP(Y[G == g], x[G == g]):.4f}" for g in pos_sites) + f" | {f[0]:.3f} | {f[1]} / {f[3]} | {f[2]} |")
    lo, hi = float(np.quantile(d, .05)), float(np.quantile(d, .95))
    sub = has
    L += ["", f"Change of the AP: {AP(Y, xm) - AP(Y, base):+.4f}, 90% interval {lo:+.4f} .. {hi:+.4f} (images resampled). Only on the {int(sub.sum()):,} panels that have another view: "
          f"AP {AP(Y[sub], base[sub]):.4f} → {AP(Y[sub], xm[sub]):.4f}; decisions at the transferred thresholds there: hotspots found {int((f0[4] & Y & sub).sum())} → {int((f1[4] & Y & sub).sum())}, "
          f"false alarms {int((f0[4] & ~Y & sub).sum())} → {int((f1[4] & ~Y & sub).sum())}.", ""]
    lab_ok = (not hv or lab_h >= 0.95) and (not nv or lab_n >= 0.95)
    works = lo > 0 and f1[0] >= f0[0]
    build = lab_ok and hi >= 0 and f1[0] >= f0[0] - 0.005
    L += [f"**Declared tests.** Labels of linked panels agree in at least 95%: {'yes' if lab_ok else 'NO'}. 'It works' on training (interval above 0, no loss of F1): {'YES' if works else 'no'}. "
          f"Candidate file allowed (not below v45): {'yes' if build else 'NO'}.", ""]
    json.dump(dict(label_hot=lab_h, label_norm=lab_n, ap_base=AP(Y, base), ap_mv=AP(Y, xm), lo=lo, hi=hi, f1_base=f0[0], f1_mv=f1[0], works=bool(works), build=bool(build), panels_with_views=int(has.sum())),
              open(os.path.join(OUT, "train.json"), "w"), indent=1)
    open(os.path.join(OUT, "train.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def stage_test():
    from dr_bench import auc as AUC
    from rc_mae import v45_state
    from scipy.stats import spearmanr
    St = v45_state()
    s, sb = St["s"], St["sb"]
    dom, col, is_hs, is_panel, mk, x4 = s["dom"], s["colour"], s["is_hs"], s["is_panel"], St["mark"], St["x4"]
    eo_of = np.load(os.path.join(ROOT, "outputs/xmodal/eo_of.npy"))
    rows, stems, img, paths, box, rof = R.setup("test")
    sidx = {st: i for i, st in enumerate(stems)}
    rows_of_shot = collections.defaultdict(list)
    for k, (d, c) in enumerate(zip(dom, col)):
        if c:
            rows_of_shot[sidx[os.path.basename(d["key"])[:-4]]].append(k)
    ids = sorted(rows_of_shot)
    A, B, H = register_sets({"false colour": (ids, [paths[i] for i in ids])}, "test")
    gap = np.array([d["gap_z"] for d in dom], float)
    views, st = link(A, B, H, rows_of_shot, eo_of, box, rof, gap)
    np.savez_compressed(os.path.join(OUT, "links_test.npz"), i=np.array([i for i, v in views.items() for j in v]), j=np.array([j for i, v in views.items() for j in v]))
    hot = is_hs | (is_panel & mk)
    fc = np.nonzero(col)[0]
    L = ["# Multi-view hotspots on the false-colour test shots [test, no labels]", "",
         f"False-colour shots: {len(ids)}; EO frame pairs registered: {len(A):,}; pairs with at least 15 linked panels: {st['pairs']:,} (median rank correlation of the hot-spot measure {st['cor_median']:.2f}); "
         f"kept: {st['kept']:,}. Panels seen in at least one other frame: {len(views):,} of {len(fc):,} ({len(views) / len(fc):.0%}); median number of other frames {np.median([len(v) for v in views.values()]):.0f}.", "",
         "## 1. Do the decisions of v45 agree between the frames of the same panel", "",
         "| group | panels | seen in another frame | share of the other views that v45 marks | marked in all other views | in none |", "|---|---|---|---|---|---|"]
    addm = col & is_panel & mk
    ad = np.nonzero(addm)[0]
    ad = ad[np.argsort(-x4[ad])]
    un = np.nonzero(col & is_panel & ~mk)[0]
    un = un[np.argsort(-x4[un])]
    groups = [("hotspots from the detector", np.nonzero(col & is_hs)[0])] + [(f"added by our scores, {n} third", p_) for n, p_ in zip(("highest", "middle", "lowest"), np.array_split(ad, 3))] + \
             [("not marked, the next 422", un[:422]), ("not marked, all others", un[422:])]
    for name, g in groups:
        w = [i for i in g if int(i) in views]
        fr = [np.mean([hot[j] for j in views[int(i)]]) for i in w]
        L.append(f"| {name} | {len(g):,} | {len(w):,} | " + (f"{np.mean(fr):.0%}" if fr else "–") + f" | {sum(f == 1 for f in fr)} | {sum(f == 0 for f in fr)} |")
    I = np.array([(i, j) for i, v in views.items() for j in v if i < j])
    dt = np.load(os.path.join(ROOT, "outputs/plan16/test_scores_G9_logit.npz"))["dino_tta"]
    L += ["", "Agreement of a score between two views of the same panel (rank correlation over " + f"{len(I):,} linked pairs): "
          + ", ".join(f"{n} {spearmanr(a[I[:, 0]], a[I[:, 1]])[0]:.2f}" for n, a in (("four-score mean", x4), ("DINOv3", dt), ("hand-made J", s["j"]), ("E4", s["e4"]))) + ".", ""]
    xm = averaged(x4, views)
    fcp = np.nonzero(col & is_panel)[0]
    n_add = int(addm.sum())
    m_new = mk.copy()
    m_new[col & is_panel] = False
    m_new[fcp[np.argsort(-xm[fcp], kind="stable")[:n_add]]] = True
    hot_new = is_hs | (is_panel & m_new)
    L += ["## 2. Candidate: the four-score mean averaged over the views, same number of false-colour marks", "",
          f"Marks swapped against v45: {int((mk & ~m_new).sum())} removed, {int((m_new & ~mk).sum())} added, of {n_add} added false-colour marks; gray images and the detector's hotspots unchanged.", "",
          "| group | share of the other views marked, v45 | with the candidate |", "|---|---|---|"]
    for name, g in (("all marked false-colour panels with another view", [i for i in np.nonzero(col & hot)[0] if int(i) in views]),):
        a_ = np.mean([np.mean([hot[j] for j in views[int(i)]]) for i in g])
        gn = [i for i in np.nonzero(col & hot_new)[0] if int(i) in views]
        b_ = np.mean([np.mean([hot_new[j] for j in views[int(i)]]) for i in gn])
        L.append(f"| {name} | {a_:.0%} ({len(g)} panels) | {b_:.0%} ({len(gn)} panels) |")
    tr = json.load(open(os.path.join(OUT, "train.json"))) if os.path.exists(os.path.join(OUT, "train.json")) else None
    L.append("")
    if tr is None or not tr["build"]:
        L.append("No file built: " + ("the training stage has not run." if tr is None else "the training result does not allow it (see train.md)."))
    elif not St["reproduces_v45"]:
        L.append("No file built: the builder does not reproduce v45.")
    else:
        name = f"{time.strftime('%Y%m%d')}_v47_v45-multiview-mean-falsecolour.json"
        sub = St["build"](m_new)
        sb.write(sub, name, os.path.join(ROOT, "outputs", "v47"))
        n_ = sb.counts(sub)
        L.append(f"File: `{name}` — {sum(n_.values()):,} objects (panel {n_['solar_panel']:,} / hotspot {n_['hotspot']:,} / crack {n_['crack']}); hotspots gray {int((hot_new & ~col).sum())}, false colour {int((hot_new & col).sum())}. "
                 "The builder reproduces v45 byte for byte without the change. Not uploaded.")
    L.append("")
    np.savez_compressed(os.path.join(OUT, "test_scores.npz"), x4=x4.astype(np.float32), x4_mv=xm.astype(np.float32), mark_v45=mk, mark_mv=m_new)
    open(os.path.join(OUT, "test.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "test"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"train": stage_train, "test": stage_test}[a.stage]()
