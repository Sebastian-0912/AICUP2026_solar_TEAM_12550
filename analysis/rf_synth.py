"""Plan 22, step 2: painted sun reflections for thermal module crops (augmentation; the label of the crop never changes).

What a real reflection looks like in our thermal crops was measured on the 373 training modules that lie 5% - 90% in an EO glare map
(analysis/rf_mask.py; brightness in units of s = noise scale of the image, analysis/dr_train.py::noise_scale):
  - the glare region always comes in over a border of the crop (it is larger than a module); it covers 7% / 21% / 67% of the module
    (10% / median / 90%);
  - inside it the module is a little brighter (median +0.55 s; 10% - 90%: -1.2 .. +2.2 s), the glow fades over about 25 px outside it;
  - the brightest part inside is 2.7 s above the rest (10% - 90%: 0.5 .. 6.6 s); labelled hotspots: 4.7 s (2.4 .. 12.7 s).
paint() draws from slightly wider ranges than these (so the networks see more than the six sites that have real glare):
  region   an ellipse whose centre lies near a crop border (radii 15 - 60 px), any angle
  glow     + A_glow * s inside the region, fading with exp(-distance / 15 px) outside;   A_glow in 0 .. 3
  glint    with probability 0.5 a brighter soft core inside the region (sigma 3 - 9 px), + A_core * s, A_core in 1.5 .. 12, speckled
  EO map   the region itself, moved by up to 3 px and widened by 2 - 4 px, like a real, imperfectly aligned and widened glare map
augment() = paint, then with probability P_EO "EO sees it": the pixels under the EO map are removed (0 = no information), exactly what
analysis/rf_mask.py does with a real glare map; otherwise the painted reflection stays in the crop ("EO misses it").
For a hotspot crop a draw is repeated if the removal would delete more than half of its hottest 1% of pixels (the label would not be
visible any more).
Checks (main): the same measures on painted crops next to the real ones; a sheet real / painted; a white blob painted into 200 EO photos
is found by the real glare code (analysis/eo_glare2.py::masks).
Outputs: outputs/reflect/synth.md, synth_sheet.jpg
Usage (repo root, env AICUP): python analysis/rf_synth.py            (checks)
                                 python analysis/rf_synth.py --bench    (fixed painted crops: test bench + one painted copy per crop)
"""
import json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/reflect")
S, P_EO = 96, 0.6
YY, XX = np.mgrid[0:S, 0:S].astype(np.float32)


def noise_scale(nb):
    v = nb[nb > 8].astype(np.float32)
    return float(1.4826 * np.median(np.abs(v - np.median(v))) + 2) if v.size else 2.0


def region(rng):
    """-> bool region (ellipse near a crop border), signed distance to its edge (positive outside)"""
    for _ in range(20):
        side, pos, off = rng.integers(4), rng.uniform(0, S), rng.uniform(-20, 25)        # centre: 'off' px inside (+) or outside (-) of one border
        cx, cy = [(off, pos), (S - off, pos), (pos, off), (pos, S - off)][side]
        rx, ry, th = rng.uniform(15, 60), rng.uniform(15, 60), rng.uniform(0, np.pi)
        dx, dy = XX - cx, YY - cy
        u, v = (dx * np.cos(th) + dy * np.sin(th)) / rx, (-dx * np.sin(th) + dy * np.cos(th)) / ry
        m = u * u + v * v <= 1
        if 0.03 * S * S <= m.sum() <= 0.75 * S * S:
            break
    d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) - cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    return m, d


def paint(crop, nb, rng):
    """-> painted crop (uint8), EO map (bool, already moved and widened), dict of what was drawn"""
    s = noise_scale(nb)
    m, d = region(rng)
    a_glow = float(np.clip(rng.normal(0.8, 1.0), 0, 3))
    add = a_glow * np.where(d <= 0, 1.0, np.exp(-np.maximum(d, 0) / 15.0))
    a_core = 0.0
    if rng.random() < 0.5:
        ys, xs = np.nonzero(m)
        k = rng.integers(len(ys))
        sg = rng.uniform(3, 9)
        a_core = float(np.clip(np.exp(rng.normal(np.log(3.5), 0.6)), 1.5, 12))
        core = np.exp(-((XX - xs[k]) ** 2 + (YY - ys[k]) ** 2) / (2 * sg * sg))
        sp = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 1.2)
        add = add + a_core * core * (1 + 0.25 * sp / (sp.std() + 1e-6))
    vis = crop > 8
    out = crop.astype(np.float32) + s * add
    out = np.where(vis, np.clip(np.rint(out), 9, 255), crop).astype(np.uint8)
    sh = rng.integers(-3, 4, 2)
    g = np.roll(np.roll(m, int(sh[0]), 0), int(sh[1]), 1).astype(np.uint8)
    r = int(rng.integers(2, 5))
    g = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return out, g, dict(a_glow=a_glow, a_core=a_core, share=float((g & vis).sum() / max(int(vis.sum()), 1)))


def augment(crop, nb, rng, y, p_eo=P_EO, force=None):
    """-> crop with a painted reflection, 'seen' (the EO map removed it or not), the EO map. force = True / False fixes 'seen'."""
    hot = None
    if y:
        v = crop[crop > 8]
        hot = crop >= np.percentile(v, 99) if v.size > 200 else None
    seen = bool(rng.random() < p_eo) if force is None else force
    for _ in range(5):
        c, g, info = paint(crop, nb, rng)
        if info["share"] > 0.75:
            continue
        if seen and hot is not None and (hot & g).sum() > 0.5 * hot.sum():
            continue
        if seen:
            c = c.copy()
            c[g] = 0
        return c, seen, g
    return crop, False, np.zeros((S, S), bool)


def bench_pair(crop, nb, seed, y):
    """one fixed painted reflection for a crop -> painted crop, the same with the EO map removed, the EO map"""
    rng = np.random.default_rng(seed)
    hot = None
    if y:
        v = crop[crop > 8]
        hot = crop >= np.percentile(v, 99) if v.size > 200 else None
    for _ in range(8):
        c, g, info = paint(crop, nb, rng)
        if info["share"] <= 0.75 and not (hot is not None and (hot & g).sum() > 0.5 * hot.sum()):
            break
    cut = c.copy()
    cut[g] = 0
    return c, cut, g


def _bench(a):
    cv2.setNumThreads(1)
    lo, hi = a
    z = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))
    crop, nb = clean_crops(z["crop"]), z["nb"]
    y = np.array([m["label"] == "hotspot" for m in json.loads(str(z["meta"]))])
    out = []
    for i in range(lo, hi):
        c, cut, g = bench_pair(crop[i], nb[i], 777000 + i, y[i])                          # the test bench: every training crop once
        c2, seen, _ = augment(crop[i], nb[i], np.random.default_rng(555000 + i), y[i])    # one painted copy for the DINOv3 layer
        out.append((c, cut, float((g & (crop[i] > 8)).sum() / max(int((crop[i] > 8).sum()), 1)), c2, seen))
    return out


def clean_crops(crop):
    """the training crops with the real EO glare maps removed (analysis/rf_mask.py)"""
    import rf_mask as RM
    G = RM.load(os.path.join(OUT, "gt_cut.npz"))[0]
    crop = crop.copy()
    for i, g in G.items():
        crop[i][g] = 0
    return crop


def make_bench():
    """-> outputs/reflect/bench_in.npy, bench_cut.npy, bench_share.npy (test bench), copy.npy, copy_seen.npy (painted training copies)"""
    from multiprocessing import Pool
    n = len(np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))["crop"])
    with Pool(24) as pool:
        res = [r for rs in pool.map(_bench, [(k, min(k + 500, n)) for k in range(0, n, 500)]) for r in rs]
    np.save(os.path.join(OUT, "bench_in.npy"), np.stack([r[0] for r in res]))
    np.save(os.path.join(OUT, "bench_cut.npy"), np.stack([r[1] for r in res]))
    np.save(os.path.join(OUT, "bench_share.npy"), np.array([r[2] for r in res], np.float32))
    np.save(os.path.join(OUT, "copy.npy"), np.stack([r[3] for r in res]))
    np.save(os.path.join(OUT, "copy_seen.npy"), np.array([r[4] for r in res]))
    print("bench and painted copies written:", n, "crops; copies with the map removed:", int(sum(r[4] for r in res)), flush=True)


def measures(crop, painted, g, nb):
    """the measures of the docstring for one crop and its map"""
    s = noise_scale(nb)
    vis = crop > 8
    out, ins = vis & ~g, vis & g
    if out.sum() < 200 or ins.sum() < 30:
        return None
    base = np.median(painted[out].astype(float))
    return (np.median(painted[ins].astype(float)) - base) / s, (np.percentile(painted[ins].astype(float), 99) - base) / s, ins.sum() / vis.sum()


def main():
    import eo_glare2 as G2
    import rf_mask as RM
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))
    crop, nb = z["crop"], z["nb"]
    meta = json.loads(str(z["meta"]))
    y = np.array([m["label"] == "hotspot" for m in meta])
    G, share, aligned, _ = RM.load(os.path.join(OUT, "gt_cut.npz"))
    real = [i for i in G if 0.05 <= share[i] <= 0.9]
    R = np.array([r for r in (measures(crop[i], crop[i], G[i], nb[i]) for i in real) if r is not None])
    rng = np.random.default_rng(0)
    src = rng.choice(np.nonzero(~y & (share == 0))[0], 3000, replace=False)
    P, kept = [], []
    for i in src:
        c, g, info = paint(crop[i], nb[i], rng)
        r = measures(crop[i], c, g, nb[i])
        if r is not None and 0.05 <= r[2] <= 0.9:
            P.append(r)
            kept.append((i, c, g))
    P = np.array(P)
    q = lambda a: " / ".join(f"{v:+.2f}" for v in np.quantile(a, [.1, .25, .5, .75, .9]))
    L = ["# Painted reflections against real ones [training crops; brightness in units of the image's noise scale]", "",
         "| measure (10% / 25% / median / 75% / 90%) | real: modules 5% - 90% in an EO glare map | painted on normal modules |", "|---|---|---|",
         f"| crops | {len(R)} | {len(P)} |",
         f"| brightening inside the map (median inside minus median outside) | {q(R[:, 0])} | {q(P[:, 0])} |",
         f"| brightest part inside the map minus median outside | {q(R[:, 1])} | {q(P[:, 1])} |",
         f"| share of the module under the map | {q(R[:, 2])} | {q(P[:, 2])} |", ""]
    # hotspot crops: how often the hottest pixels survive the removal
    hs = np.nonzero(y)[0]
    lost = tries = 0
    for i in hs:
        v = crop[i][crop[i] > 8]
        hot = crop[i] >= np.percentile(v, 99)
        for _ in range(3):
            c, g, info = paint(crop[i], nb[i], rng)
            tries += 1
            lost += int((hot & g).sum() > 0.5 * hot.sum())
    L += [f"Hotspot crops: in {lost} of {tries} draws ({lost / tries:.0%}) the EO map covers more than half of the hottest 1% of the pixels; these draws are repeated in training (the label would not be visible).", ""]
    # EO check: a white blob painted into EO photos is found by the real glare code
    stems = sorted({m["stem"] for m in meta})
    pick = rng.choice(len(stems), 200, replace=False)
    found, iou, already = 0, [], 0
    for k in pick:
        im = cv2.imread(os.path.join(ROOT, "data/train/EO/image", stems[k] + ".jpg"))
        if im is None:
            continue
        vis = im.max(2) > 8
        ys, xs = np.nonzero(vis)
        if len(ys) < 5000:
            continue
        j = rng.integers(len(ys))
        sg = rng.uniform(50, 160)
        blob = 255.0 * np.exp(-((np.arange(im.shape[1])[None] - xs[j]) ** 2 + (np.arange(im.shape[0])[:, None] - ys[j]) ** 2) / (2 * sg * sg))
        im2 = np.where(vis[..., None], np.clip(im.astype(np.float32) + 1.6 * blob[..., None], 0, 255), im).astype(np.uint8)
        m_before, m_after = G2.masks(im)[1], G2.masks(im2)[1]
        want = cv2.resize(((1.6 * blob > 110) & vis).astype(np.uint8), (480, 270), interpolation=cv2.INTER_AREA) > 0
        new = m_after & ~m_before
        already += int(m_before.any())
        if want.sum() >= 150:
            hit = (new & want).sum() / want.sum()
            found += int(hit >= 0.5)
            iou.append((new & want).sum() / max((new | want).sum(), 1))
    L += [f"EO check: a white blob (soft, 50 - 160 px wide) painted into {len(iou)} EO photos: the real glare code finds at least half of the painted area in {found} of them "
          f"(median overlap of found and painted area {np.median(iou):.2f}); {already} of the photos had a glare region before.", ""]
    # sheet: real (original | cleaned) and painted (painted | cleaned)
    def tile(a, b, txt):
        t = np.hstack([cv2.resize(a, (120, 120), interpolation=cv2.INTER_NEAREST), cv2.resize(b, (120, 120), interpolation=cv2.INTER_NEAREST)])
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(t, (0, 0), (239, 13), (0, 0, 0), -1)
        cv2.putText(t, txt, (2, 10), 0, 0.33, (0, 255, 255), 1, cv2.LINE_AA)
        return t
    order = sorted(real, key=lambda i: -(np.percentile(crop[i][G[i] & (crop[i] > 8)], 99) if (G[i] & (crop[i] > 8)).sum() > 30 else 0))
    rows_ = [tile(crop[i], RM.clean(crop[i], G[i]), f"REAL {meta[i]['group']} share {share[i]:.2f}") for i in order[:12] + list(rng.choice(order[12:], 12, replace=False))]
    for i, c, g in kept[:24]:
        rows_.append(tile(c, RM.clean(c, g), f"PAINTED {meta[i]['group']}"))
    for i in rng.choice(hs, 12, replace=False):
        c, seen, g = augment(crop[i], nb[i], rng, 1, force=True)
        rows_.append(tile(crop[i], c, f"HOTSPOT {meta[i]['group']} painted+removed"))
    cv2.imwrite(os.path.join(OUT, "synth_sheet.jpg"), np.vstack([np.hstack(rows_[k:k + 6]) for k in range(0, len(rows_) - len(rows_) % 6, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    open(os.path.join(OUT, "synth.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--bench" in sys.argv:
        make_bench()
    else:
        main()
