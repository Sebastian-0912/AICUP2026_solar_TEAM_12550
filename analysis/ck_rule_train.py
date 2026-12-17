"""Crack bench: the multi-view rule chosen on TRAINING LABELS ONLY (no look at the test set), and where training puts crack labels.

The rule of analysis/cand_crack.py (v33) was first shaped while looking at test boxes. Here its design choices are put to the
training labels, so that the choice can be made, and written down, without the test set.
Every pair of EO training images of one site, each with at most 40 modules, is registered exactly as on the test set
(analysis/ck_register.py: ORB + RANSAC homography, at least 40 inliers, visible masks fit with IoU >= 0.85).
  Part 1  completing missed frames. Seeds = the labelled cracks of a site with a random quarter removed (the classifier of v16 finds
          27 of the 36 frames of the repeated test module); 20 repetitions. Four rules add boxes:
            direct         a seed of another frame lands on the box
            direct + look  ... and the appearance model gives 0.5 or more
            chain          boxes that land on each other in both directions are chained into tracks; a track with at least 3 seeds,
                           which are at least half of its frames, becomes crack in all its frames
            chain + look   ... only the frames where the appearance model gives 0.5 or more
          Counted: added boxes that are removed cracks (right), added boxes labelled normal (wrong).
          Appearance model: DINOv3 linear classifier averaged over 10 views, the site held out ('D tta' of analysis/ck_eval.py).
  Part 2  spreading a false alarm. Seeds = the modules labelled normal that a held-out single ResNet (the kind of classifier v16
          uses) scores 0.5 or more, on all sites. How many more normal modules does each rule turn into cracks?
  Part 3  where training puts crack labels: by the number of modules in the image, and what label the same physical module carries
          in the other frames it is carried into.
Outputs: outputs/crack_bench/rule_train.md, mv_pairs_train.npz
Usage (repo root, env AICUP): python analysis/ck_rule_train.py
"""
import os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_multiview as MV
import ck_register as R
import roof_match as RM
from ck_resnet import OUT

BINS = ((1, 6), (7, 12), (13, 24), (25, 40))


def pairs_of(paths, rof, G_img, nm):
    pp = os.path.join(OUT, "mv_pairs_train.npz")
    if os.path.exists(pp):
        z = np.load(pp)
        return z["a"], z["b"], z["H"]
    A, B, H = [], [], []
    for site in sorted(set(G_img)):
        ims = np.nonzero((G_img == site) & (nm <= 40))[0]
        if len(ims) < 2:
            continue
        with Pool(16) as p:
            MV._F = p.map(RM._feat, [paths[i] for i in ims], chunksize=8)
        with Pool(16) as p:                                                             # forked after _F is set
            res = p.map(MV._row, range(len(ims)), chunksize=2)
        n = 0
        for a, out in res:
            for b, h, _, _ in out:
                A.append(ims[a]), B.append(ims[b]), H.append(h)
                n += 1
        print(f"{site}: {len(ims)} images, {len(ims) * (len(ims) - 1) // 2:,} pairs, registered {n:,}", flush=True)
    A, B, H = np.array(A), np.array(B), np.array(H).reshape(-1, 3, 3)
    np.savez_compressed(pp, a=A, b=B, H=H)
    return A, B, H


def main():
    rows, stems, img, paths, box, rof = R.setup("train")
    Y = np.array([r["label"] == "crack" for r in rows])
    G = np.array([r["group"] for r in rows])
    nm = np.array([len(r) for r in rof])
    G_img = np.array([G[r[0]] for r in rof])
    oof = np.load(os.path.join(OUT, "oof.npz"))
    look, single = oof["D tta"], oof["R one seed"]
    A, B, H = pairs_of(paths, rof, G_img, nm)
    src, dst = [], []                                                                   # every landing: box of one frame -> box of another frame
    for a, b, h in zip(A, B, H):
        for x, y, hh in ((a, b, h), (b, a, np.linalg.inv(h))):
            for i in rof[x]:
                pt = R.carry(hh, box[i])
                if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                    j = R.hit(pt, box, rof[y])
                    if j >= 0:
                        src.append(i), dst.append(j)
    src, dst = np.array(src), np.array(dst)
    fwd = set(zip(src.tolist(), dst.tolist()))
    mutual = np.array([(j, i) in fwd for i, j in zip(src.tolist(), dst.tolist())])
    par = np.arange(len(rows))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for i, j in zip(src[mutual], dst[mutual]):
        par[find(i)] = find(j)
    root = np.array([find(i) for i in range(len(rows))])
    _, tr, n_in = np.unique(root, return_inverse=True, return_counts=True)
    tracks = []
    for t in np.nonzero(n_in > 1)[0]:
        r = np.nonzero(tr == t)[0]
        if len(set(img[r])) == len(r):                                                  # two boxes of one image: not one module
            tracks.append(r)
    in_reg = np.zeros(len(rows), bool)
    in_reg[np.unique(src)] = True

    def direct(seed, k=1):
        """boxes that seeds of at least k different frames land on"""
        m = seed[src] & ~seed[dst]
        fr = np.unique(np.stack([img[src[m]], dst[m]], 1), axis=0)                      # (seed frame, target box), once each
        n = np.bincount(fr[:, 1], minlength=len(rows)) if len(fr) else np.zeros(len(rows), int)
        return n >= k

    def chain(seed):
        out = np.zeros(len(rows), bool)
        for r in tracks:
            k = int(seed[r].sum())
            if k >= 3 and 2 * k >= len(r):
                out[r[~seed[r]]] = True
        return out
    rules = {"direct": direct, "direct + look": lambda s: direct(s) & (look >= 0.5), "direct from 2+ frames": lambda s: direct(s, 2),
             "direct from 2+ frames + look": lambda s: direct(s, 2) & (look >= 0.5), "direct from 3+ frames + look": lambda s: direct(s, 3) & (look >= 0.5),
             "chain": chain, "chain + look": lambda s: chain(s) & (look >= 0.5)}

    L = ["# The multi-view crack rule put to the training labels [training data only]", "",
         f"EO training images with at most 40 modules: {int((nm <= 40).sum())} of {len(nm)}; registered pairs within a site: {len(A):,}; landings of a box on a box of another frame: {len(src):,}; "
         f"multi-view tracks: {len(tracks):,}.", "",
         "## Part 1: completing missed frames (seeds = labelled cracks with a random quarter removed; averages over 20 repetitions)", "",
         "| site | rule | removed cracks per run | added and right, per run | added and labelled normal, per run | different boxes labelled normal that were ever added | share of the removed cracks recovered |", "|---|---|---|---|---|---|---|"]
    rs = np.random.RandomState(0)
    drops = [rs.rand(len(rows)) < 0.25 for _ in range(20)]
    tot = {}
    for site in ("G01", "G04", "G07", "all three"):
        ms = np.isin(G, ["G01", "G04", "G07"]) if site == "all three" else (G == site)
        for name, f in rules.items():
            rem = reach = good = bad = 0
            wrong = np.zeros(len(rows), bool)
            for d in drops:
                seed = Y & ~d
                gone = Y & d & ms
                add = f(seed) & ms
                rem += int(gone.sum())
                reach += int((gone & in_reg).sum())
                good += int((add & gone).sum())
                bad += int((add & ~Y).sum())
                wrong |= add & ~Y
            tot[(site, name)] = (good, bad)
            L.append(f"| {site} | {name} | {rem / 20:.1f} | {good / 20:.1f} | {bad / 20:.1f} | {int(wrong.sum())}"
                     + (" (" + ", ".join(sorted(f"{rows[i]['stem']}#{rows[i]['idx']}" for i in np.nonzero(wrong)[0])) + ")" if 0 < wrong.sum() <= 4 and name == "direct" else "") + f" | {good / max(rem, 1):.0%} |")
    L += ["", "## Part 2: spreading a false alarm (seeds = normal modules that a held-out single ResNet scores 0.5 or more)", ""]
    fa = ~Y & (single >= 0.5)
    L += [f"False alarms of the held-out classifier: {int(fa.sum())} modules in {len(set(img[fa]))} images (sites: " + ", ".join(f"{g} {int((fa & (G == g)).sum())}" for g in sorted(set(G[fa]))) + "). "
          f"In images that are registered to another frame: {int((fa & in_reg).sum())}.", "",
          "| rule | further normal modules turned into cracks | further labelled cracks found |", "|---|---|---|"]
    for name, f in rules.items():
        add = f(fa)
        L.append(f"| {name} | {int((add & ~Y).sum())} | {int((add & Y).sum())} |")
    L += ["", "The same with the true seeds a held-out classifier finds (labelled cracks it scores 0.5 or more, plus its false alarms):", "",
          "| rule | seeds: cracks / false alarms | added and labelled crack | added and labelled normal |", "|---|---|---|---|"]
    real = single >= 0.5
    for name, f in rules.items():
        add = f(real)
        L.append(f"| {name} | {int((real & Y).sum())} / {int((real & ~Y).sum())} | {int((add & Y).sum())} | {int((add & ~Y).sum())} |")
    L += ["", "## Part 3: where training puts crack labels", "",
          "| modules in the image | training images | images with a crack label | crack labels | sites |", "|---|---|---|---|---|"]
    yi = np.array([Y[r].any() for r in rof])
    for lo, hi in BINS + ((41, 100), (101, 10000)):
        ims = np.nonzero((nm >= lo) & (nm <= hi))[0]
        L.append(f"| {lo} – {hi if hi < 10000 else '...'} | {len(ims)} | {int(yi[ims].sum())} | {int(sum(Y[rof[i]].sum() for i in ims))} | {', '.join(sorted({G_img[i] for i in ims if yi[i]})) or '–'} |")
    L += ["", "The same physical module in other frames: a module labelled crack is carried into every registered frame of its site; label of the module it lands on, by the number of modules in that frame.", "",
          "| site | modules in the target frame | landings | labelled crack | labelled normal |", "|---|---|---|---|---|"]
    m = Y[src]
    for site in ("G01", "G04", "G07"):
        for lo, hi in BINS:
            k = m & (G[src] == site) & (nm[img[dst]] >= lo) & (nm[img[dst]] <= hi)
            if k.any():
                L.append(f"| {site} | {lo} – {hi} | {int(k.sum())} | {int(Y[dst[k]].sum())} ({Y[dst[k]].mean():.1%}) | {int((~Y[dst[k]]).sum())} |")
    # frames of a cracked module that are labelled normal: how they differ (size of the module in the frame)
    w = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    k = m & ~Y[dst]
    if k.any():
        L += ["", f"Landings on a module labelled normal: {int(k.sum())} on {len(set(dst[k].tolist()))} boxes in {len(set(img[dst[k]].tolist()))} images. "
              f"Median module area in these frames: {np.median(w[dst[k]]):,.0f} px²; in the frames where the landing is labelled crack: {np.median(w[dst[m & Y[dst]]]):,.0f} px². "
              f"Appearance score (site held out) at 0.5 or more: {np.mean(look[dst[k]] >= 0.5):.0%} of the landings on normal labels, {np.mean(look[dst[m & Y[dst]]] >= 0.5):.0%} of the landings on crack labels."]
    L.append("")
    open(os.path.join(OUT, "rule_train.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
