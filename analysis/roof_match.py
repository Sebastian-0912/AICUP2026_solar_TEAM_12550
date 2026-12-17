"""Which EO test frames show a roof that is also in the training images? All pairs of test and training EO images are registered.

Same registration as analysis/ck_register.py (ORB key points on the half-size gray image, ratio test, RANSAC homography, at least 40
inliers, and the warped visible mask must fit the other image's mask: IoU >= 0.85 inside the common area). No pre-selection: every
test image against every training image. Then every labelled training module is carried into the test frame (centre of its box) and
the test box it lands on collects the label.
Outputs: outputs/crack_bench/roof_pairs.npz (test image, training image, inliers, mask IoU, homography training -> test),
         roof_match.md, roof_votes.npz (per test EO box: landings of training crack modules / of training normal modules)
Usage (repo root, env AICUP): python analysis/roof_match.py
"""
import csv, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_register as R
from ck_resnet import OUT, ROOT

_F = {}


def feats(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    kp, de = cv2.ORB_create(4000).detectAndCompute(s, (s > 8).astype(np.uint8) * 255)
    return (np.float32([k.pt for k in kp]) * 2 if kp else np.zeros((0, 2), np.float32), de, cv2.resize((g > 8).astype(np.uint8), (g.shape[1] // 4, g.shape[0] // 4), interpolation=cv2.INTER_NEAREST))


def _feat(p):
    cv2.setNumThreads(1)
    return feats(p)


def _row(b):
    """one test image against all training images -> [(train index, H train->test, inliers, iou)]"""
    cv2.setNumThreads(1)
    out = []
    for a in range(len(_F["train"])):
        R._KP[("a", a)], R._KP[("b", b)] = _F["train"][a], _F["test"][b]
        r = R.register(("a", a), ("b", b))
        if r is not None:
            out.append((a, r[0], r[1], r[2]))
    return b, out


def main():
    rows, stems, img, paths, box, rof = R.setup("train")
    trows, tstems, timg, tpaths, tbox, trof = R.setup("test")
    Y = np.array([r["label"] == "crack" for r in rows])
    G = np.array([r["group"] for r in rows])
    gimg = np.array([G[r[0]] for r in rof])
    pp = os.path.join(OUT, "roof_pairs.npz")
    if not os.path.exists(pp):
        with Pool(16) as p:
            _F["train"] = p.map(_feat, paths, chunksize=8)
            _F["test"] = p.map(_feat, tpaths, chunksize=8)
        print("key points done", flush=True)
        with Pool(16) as p:                                                             # forked after _F is filled: the workers share it
            res = p.map(_row, range(len(tpaths)), chunksize=4)
        T, A, I, U, H = [], [], [], [], []
        for b, out in res:
            for a, h, n, u in out:
                T.append(b), A.append(a), I.append(n), U.append(u), H.append(h)
        np.savez_compressed(pp, test=np.array(T), train=np.array(A), inliers=np.array(I), iou=np.array(U), H=np.array(H).reshape(-1, 3, 3))
    z = np.load(pp)
    T, A, H = z["test"], z["train"], z["H"]
    nm_t, nm_a = np.array([len(r) for r in trof]), np.array([len(r) for r in rof])
    votes = np.zeros((len(trows), 2), np.int32)                                         # crack landings, normal landings
    for b, a, h in zip(T, A, H):
        for i in rof[a]:
            pt = R.carry(h, box[i])
            if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                j = R.hit(pt, tbox, trof[b])
                if j >= 0:
                    votes[j, 0 if Y[i] else 1] += 1
    np.savez_compressed(os.path.join(OUT, "roof_votes.npz"), votes=votes)
    tk = np.load(os.path.join(OUT, "tracks.npz"))
    crack = tk["crack"]
    sc = {(r["stem"], r["idx"]): float(r["score"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/crack_cls/test_scores.csv")))}
    s = np.array([sc[(r["stem"], r["idx"])] for r in trows])
    site_of = {}
    for b, a in zip(T, A):
        site_of.setdefault(int(b), {}).setdefault(gimg[a], 0)
        site_of[int(b)][gimg[a]] += 1
    main_site = {b: max(v, key=v.get) for b, v in site_of.items()}
    L = ["# EO test frames that show a roof of the training set", "",
         f"{len(tpaths)} test images x {len(paths)} training images registered pair by pair. Registered pairs: {len(T):,}. Test images that register to at least one training image: "
         f"**{len(site_of)}** of {len(tpaths)}.", "",
         "| training site | test images on that roof | of them with at most 40 modules | training images of the site | training crack modules of the site | test boxes a training crack lands on | "
         "of these: crack decision in v16 | not marked in v16 |", "|---|---|---|---|---|---|---|---|"]
    for g in sorted(set(main_site.values())):
        bs = [b for b, q in main_site.items() if q == g]
        m = np.isin(timg, bs)
        hitc = m & (votes[:, 0] > 0)
        L.append(f"| {g} | {len(bs)} | {int((nm_t[bs] <= 40).sum())} | {int((gimg == g).sum())} | {int(Y[G == g].sum())} | {int(hitc.sum())} | {int((hitc & crack).sum())} | {int((hitc & ~crack).sum())} |")
    con = (votes[:, 0] >= 2) & (votes[:, 0] > 3 * votes[:, 1])
    L += ["", "## Test boxes and the training labels that land on them", "",
          f"'Confirmed' = at least 2 training crack modules land on the box and they outnumber normal landings 3 to 1: {int(con.sum())} boxes, of them {int((con & crack).sum())} are crack decisions of v16.", "",
          "| test image | modules | training crack landings | training normal landings | classifier score | crack decision in v16 |", "|---|---|---|---|---|---|"]
    for j in np.argsort(-votes[:, 0]):
        if votes[j, 0] == 0:
            break
        L.append(f"| {tstems[timg[j]][5:]} | {nm_t[timg[j]]} | {votes[j, 0]} | {votes[j, 1]} | {s[j]:.2f} | {'yes' if crack[j] else ''} |")
    on_known = np.isin(timg, list(site_of))
    L += ["", f"Crack decisions of v16 on a known roof: {int((crack & on_known).sum())} of {int(crack.sum())}; of them with only NORMAL training landings (2 or more): "
          f"{int((crack & (votes[:, 0] == 0) & (votes[:, 1] >= 2)).sum())}.", "",
          "Test images per training site (file numbers): " + "; ".join(f"{g}: " + ", ".join(sorted(tstems[b][5:] for b, q in main_site.items() if q == g)) for g in sorted(set(main_site.values()))), ""]
    open(os.path.join(OUT, "roof_match.md"), "w").write("\n".join(L) + "\n")
    np.savez_compressed(os.path.join(OUT, "roof_sites.npz"), test_img=np.array(sorted(main_site)), site=np.array([main_site[b] for b in sorted(main_site)]))
    print("\n".join(L))


if __name__ == "__main__":
    main()
