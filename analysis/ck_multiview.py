"""Crack decisions made consistent across the frames that show the same physical module (multi-view completion), on roofs the
training set does not cover.

1. Every pair of EO test images with at most 40 modules is registered (analysis/ck_register.py: ORB + RANSAC homography, at least
   40 inliers, visible masks must fit with IoU >= 0.85).
2. A box of A is linked to the box of B it lands on if the link also holds in the other direction (B's box lands back on A's box).
   Linked boxes are chained into multi-view tracks: one track = one physical module.
3. Tracks on a roof that also appears in the training images (analysis/roof_match.py) are left alone: there the training labels show
   that 'crack' can follow what is visible in a frame (the dark blob of the G07 roof is labelled crack only in the frames that show it).
4. Declared rule for the other roofs: a track with at least 3 crack decisions in v16, which are at least half of its frames, is a
   cracked module; all its frames become crack. Training check of the idea: a labelled crack module carried into another frame lands
   on a module labelled crack in 100% (G01, G07) and 99.1% (G04) of the cases among similar frames, 94% over all frames of G01.
Outputs: outputs/crack_bench/multiview.md, multiview.npz (test rows to add), mv_pairs.npz
Usage (repo root, env AICUP): python analysis/ck_multiview.py
"""
import csv, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_register as R
import roof_match as RM
from ck_resnet import OUT, ROOT

_F = []


def _row(a):
    cv2.setNumThreads(1)
    out = []
    for b in range(a + 1, len(_F)):
        R._KP[("t", a)], R._KP[("t", b)] = _F[a], _F[b]
        r = R.register(("t", a), ("t", b))
        if r is not None:
            out.append((b, r[0], r[1], r[2]))
    return a, out


def main():
    rows, stems, img, paths, box, rof = R.setup("test")
    nm = np.array([len(r) for r in rof])
    ok = np.nonzero(nm <= 40)[0]
    pp = os.path.join(OUT, "mv_pairs.npz")
    if not os.path.exists(pp):
        global _F
        with Pool(16) as p:
            _F = p.map(RM._feat, [paths[i] for i in ok], chunksize=8)
        with Pool(16) as p:
            res = p.map(_row, range(len(ok)), chunksize=2)
        A, B, H = [], [], []
        for a, out in res:
            for b, h, n, u in out:
                A.append(ok[a]), B.append(ok[b]), H.append(h)
        np.savez_compressed(pp, a=np.array(A), b=np.array(B), H=np.array(H).reshape(-1, 3, 3))
    z = np.load(pp)
    tk = np.load(os.path.join(OUT, "tracks.npz"))
    crack = tk["crack"]
    sc = {(r["stem"], r["idx"]): float(r["score"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/crack_cls/test_scores.csv")))}
    s = np.array([sc[(r["stem"], r["idx"])] for r in rows])
    v1 = np.array([r["label"] == "v1_crack" for r in rows])
    par = np.arange(len(rows))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    links = 0
    for a, b, h in zip(z["a"], z["b"], z["H"]):
        hi = np.linalg.inv(h)
        for i in rof[a]:
            pt = R.carry(h, box[i])
            if not (0 <= pt[0] < 1920 and 0 <= pt[1] < 1080):
                continue
            j = R.hit(pt, box, rof[b])
            if j < 0:
                continue
            back = R.carry(hi, box[j])
            if R.hit(back, box, rof[a]) == i:
                par[find(i)] = find(j)
                links += 1
    root = np.array([find(i) for i in range(len(rows))])
    _, tr, n_in = np.unique(root, return_inverse=True, return_counts=True)
    known = {}
    rs = np.load(os.path.join(OUT, "roof_sites.npz"))
    for b, g in zip(rs["test_img"], rs["site"]):
        known[int(b)] = str(g)
    tracks = []
    for t in np.nonzero(n_in > 1)[0]:
        r = np.nonzero(tr == t)[0]
        if len(set(img[r])) < len(r):
            continue                                                                    # two boxes of one image: not one module
        tracks.append(r)
    add = []
    L = ["# Multi-view completion of the crack decisions [test, no labels]", "",
         f"EO test images with at most 40 modules: {len(ok)}; registered pairs: {len(z['a']):,}; mutual box links: {links:,}; multi-view tracks (one physical module in 2 or more frames): {len(tracks):,}. "
         f"Test images on a roof of the training set: {len(known)}.", "",
         "## Tracks with at least one crack decision in v16, one detector crack (v1) or one classifier score of 0.5 or more", "",
         "| frames | crack decisions in v16 | detector cracks (v1) | classifier score: lowest / median / highest | roof in the training set | rule | frames that would be added (file number: score) |", "|---|---|---|---|---|---|---|"]
    for r in sorted(tracks, key=lambda r: (-int(crack[r].sum()), -len(r))):
        if not (crack[r].any() or v1[r].any() or (s[r] >= 0.5).any()):
            continue
        sites = {known[i] for i in img[r] if i in known}
        k, n = int(crack[r].sum()), len(r)
        if sites:
            rule = "left alone (training roof)"
        elif k >= 3 and 2 * k >= n:
            rule = "complete"
            add += [int(i) for i in r if not crack[i]]
        else:
            rule = "no change"
        miss = [i for i in r if not crack[i]]
        L.append(f"| {n} | {k} | {int(v1[r].sum())} | {s[r].min():.2f} / {np.median(s[r]):.2f} / {s[r].max():.2f} | {', '.join(sorted(sites)) or ''} | {rule} | "
                 + (", ".join(f"{stems[img[i]][5:]}: {s[i]:.2f}" for i in sorted(miss, key=lambda i: -s[i])[:14]) + (" ..." if len(miss) > 14 else "") if rule == "complete" else f"({len(miss)} frames not marked)") + " |")
    in_tr = np.zeros(len(rows), bool)
    for r in tracks:
        in_tr[r] = True
    L += ["", f"Crack decisions of v16 that are in no multi-view track: {int((crack & ~in_tr).sum())} of {int(crack.sum())}.",
          f"**Boxes added by the rule: {len(add)}** in images " + ", ".join(sorted(stems[img[i]][5:] for i in add)) + ".", ""]
    np.savez_compressed(os.path.join(OUT, "multiview.npz"), add=np.array(add, int), track=np.array([tr[i] if in_tr[i] else -1 for i in range(len(rows))]))
    open(os.path.join(OUT, "multiview.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
