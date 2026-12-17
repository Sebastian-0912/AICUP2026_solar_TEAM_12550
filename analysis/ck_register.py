"""Crack bench: the same physical module in several EO frames, found by registering the frames (multi-view check / propagation).

analysis/ck_tracks.py links boxes only when two frames show the same view. Many frames show the same roof from a shifted position.
Here two frames A, B are registered with a homography: ORB key points on the gray images (half size), ratio test, RANSAC. The result
is accepted only if it has at least 40 inliers AND the visible (non-black) mask of A, warped into B, overlaps B's visible mask well
inside the common area (IoU >= 0.85). The second test rejects alignments that are off by one module on a regular array, because the
outline of the array then no longer fits. Frames with more than 40 modules are not used (too regular to trust).
A box of A is carried into B by mapping its centre; it lands on the box of B that contains the point.
  --stage train   [training data, labels] does a module labelled crack in A carry the label crack in B? (how consistent are the labels
                  across frames, and how reliable is the carrying step)
  --stage test    [test, no labels] seeds = crack decisions of v16; for every other frame of the same roof: which box do the seeds land on,
                  how many seeds agree, what is its classifier score
Outputs: outputs/crack_bench/register_train.md, register_test.md, register_test.npz
Usage (repo root, env AICUP): python analysis/ck_register.py --stage train | test
"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ck_resnet import OUT, ROOT, rows_of

_KP = {}


def load(path):
    if path not in _KP:
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        s = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
        kp, de = cv2.ORB_create(4000).detectAndCompute(s, (s > 8).astype(np.uint8) * 255)
        _KP[path] = (np.float32([k.pt for k in kp]) * 2 if kp else np.zeros((0, 2), np.float32), de, cv2.resize((g > 8).astype(np.uint8), (g.shape[1] // 4, g.shape[0] // 4), interpolation=cv2.INTER_NEAREST))
    return _KP[path]


def register(pa, pb):
    """-> (H mapping A to B, inliers, mask IoU) or None"""
    (ka, da, ma), (kb, db, mb) = load(pa), load(pb)
    if da is None or db is None or len(ka) < 50 or len(kb) < 50:
        return None
    mm = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in mm if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 40:
        return None
    H, inl = cv2.findHomography(ka[[m.queryIdx for m in good]], kb[[m.trainIdx for m in good]], cv2.RANSAC, 4.0)
    if H is None or int(inl.sum()) < 40:
        return None
    S = np.diag([0.25, 0.25, 1.0])
    Hs = S @ H @ np.linalg.inv(S)
    h, w = mb.shape
    wa = cv2.warpPerspective(ma, Hs, (w, h), flags=cv2.INTER_NEAREST)
    area = cv2.warpPerspective(np.ones_like(ma), Hs, (w, h), flags=cv2.INTER_NEAREST) > 0
    if area.sum() < 0.3 * h * w:
        return None
    iou = float(((wa > 0) & (mb > 0) & area).sum() / max((((wa > 0) | (mb > 0)) & area).sum(), 1))
    return (H, int(inl.sum()), iou) if iou >= 0.85 else None


def carry(H, box):
    c = np.float32([[[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]]])
    return cv2.perspectiveTransform(c, H)[0, 0]


def thumbs(paths):
    th = []
    for p in paths:
        g = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        th.append((g - g.mean()) / (g.std() + 1e-6))
    th = np.stack(th)
    return th @ th.T / th.shape[1]


def setup(split):
    rows = rows_of(split)
    stems, img = np.unique([r["stem"] for r in rows], return_inverse=True)
    paths = [os.path.join(ROOT, "data", f"{split}/EO/image", s + ".jpg") for s in stems]
    box = np.array([[float(r[k]) for k in ("x0", "y0", "x1", "y1")] for r in rows], np.float32)
    return rows, stems, img, paths, box, [np.nonzero(img == i)[0] for i in range(len(stems))]


def hit(pt, box, ids):
    b = box[ids]
    m = (b[:, 0] <= pt[0]) & (pt[0] <= b[:, 2]) & (b[:, 1] <= pt[1]) & (pt[1] <= b[:, 3])
    k = np.nonzero(m)[0]
    if len(k) == 0:
        return -1
    return int(ids[k[np.argmin(((b[k, 0] + b[k, 2]) / 2 - pt[0]) ** 2 + ((b[k, 1] + b[k, 3]) / 2 - pt[1]) ** 2)]])


def _pair(a):
    pa, pb = a
    r = register(pa, pb)
    return None if r is None else (r[0], r[1], r[2])


def stage_train():
    rows, stems, img, paths, box, rof = setup("train")
    Y = np.array([r["label"] == "crack" for r in rows])
    G = np.array([r["group"] for r in rows])
    gimg = np.array([G[r[0]] for r in rof])
    nmod = np.array([len(r) for r in rof])
    L = ["# Carrying a module from one EO frame to another: check on the training labels", "",
         "For every image A that holds a labelled crack and every other image B of the same site among the 12 most similar images (thumbnail correlation), with at most 40 modules each: "
         "register A to B; carry every crack module of A into B; look at the label of the module it lands on.", "",
         "| site | crack modules | pairs tried | pairs registered | crack modules carried into a frame | landed on a module | of these labelled crack | landed on a module labelled normal | "
         "normal modules carried the same way: landed on a crack |", "|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for site in ("G01", "G04", "G07"):
        ims = np.nonzero((gimg == site) & (nmod <= 40))[0]
        corr = thumbs([paths[i] for i in ims])
        np.fill_diagonal(corr, -1)
        jobs = []
        for a_, a in enumerate(ims):
            if not Y[rof[a]].any():
                continue
            for b_ in np.argsort(-corr[a_])[:12]:
                jobs.append((a, ims[b_]))
        with Pool(20) as p:
            out = p.map(_pair, [(paths[a], paths[b]) for a, b in jobs], chunksize=8)
        n_reg = carried = landed = pos = neg_hit = n_neg = neg_on_crack = 0
        for (a, b), r in zip(jobs, out):
            if r is None:
                continue
            n_reg += 1
            H = r[0]
            h, w = 1080, 1920
            for i in rof[a]:
                pt = carry(H, box[i])
                if not (0 <= pt[0] < w and 0 <= pt[1] < h):
                    continue
                j = hit(pt, box, rof[b])
                if Y[i]:
                    carried += 1
                    if j >= 0:
                        landed += 1
                        pos += bool(Y[j])
                        neg_hit += not Y[j]
                elif j >= 0:
                    n_neg += 1
                    neg_on_crack += bool(Y[j])
        res[site] = dict(pairs=len(jobs), registered=n_reg, carried=carried, landed=landed, crack=pos, normal=neg_hit, neg=n_neg, neg_on_crack=neg_on_crack)
        L.append(f"| {site} | {int(Y[G == site].sum())} | {len(jobs)} | {n_reg} | {carried} | {landed} | {pos} ({pos / max(landed, 1):.1%}) | {neg_hit} | {neg_on_crack} of {n_neg} ({neg_on_crack / max(n_neg, 1):.2%}) |")
    L.append("")
    open(os.path.join(OUT, "register_train.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(OUT, "register_train.json"), "w"), indent=1)
    print("\n".join(L))


def stage_test():
    rows, stems, img, paths, box, rof = setup("test")
    z = np.load(os.path.join(OUT, "tracks.npz"))
    crack = z["crack"]
    sc = {(r["stem"], r["idx"]): float(r["score"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/crack_cls/test_scores.csv")))}
    s = np.array([sc[(r["stem"], r["idx"])] for r in rows])
    v1 = np.array([r["label"] == "v1_crack" for r in rows])
    nmod = np.array([len(r) for r in rof])
    ok = nmod <= 40
    corr = thumbs(paths)
    np.fill_diagonal(corr, -1)
    seeds = [i for i in np.nonzero(crack)[0] if ok[img[i]]]
    jobs = []
    for a in sorted({img[i] for i in seeds}):
        for b in np.nonzero(ok & (corr[a] >= 0.3))[0]:
            if b != a:
                jobs.append((a, b))
    with Pool(20) as p:
        out = p.map(_pair, [(paths[a], paths[b]) for a, b in jobs], chunksize=8)
    reg = {(a, b): r for (a, b), r in zip(jobs, out) if r is not None}
    votes = {}                                                                          # target row -> list of seed rows
    miss = {}                                                                           # target image -> seeds that land inside the frame but on no box
    for (a, b), r in reg.items():
        for i in seeds:
            if img[i] != a:
                continue
            pt = carry(r[0], box[i])
            if not (0 <= pt[0] < 1920 and 0 <= pt[1] < 1080):
                continue
            j = hit(pt, box, rof[b])
            if j >= 0:
                votes.setdefault(j, []).append(i)
            else:
                miss.setdefault(b, []).append(i)
    tgt = np.array(sorted(votes))
    n = np.array([len(votes[j]) for j in tgt])
    nimg = np.bincount(img[tgt], minlength=len(stems))
    # per target image: the box with the most votes
    best = {}
    for j, k in zip(tgt, n):
        b = img[j]
        if b not in best or k > best[b][1]:
            best[b] = (j, k)
    L = ["# Crack decisions of v16 carried into the other frames of the same roof [test, no labels: check]", "",
         f"Seeds: the {len(seeds)} crack decisions of v16 in images with at most 40 modules. Image pairs tried: {len(jobs):,}; registered: {len(reg):,}. "
         f"Boxes that at least one seed lands on: {len(tgt)}, in {int((nimg > 0).sum())} images.", "",
         "Agreement check: seeds that land on a box which is itself a crack decision of v16: "
         f"{sum(len(votes[j]) for j in tgt if crack[j])} landings on {int(crack[tgt].sum())} boxes; landings on other boxes: {sum(len(votes[j]) for j in tgt if not crack[j])} on {int((~crack[tgt]).sum())} boxes.", "",
         "## Boxes that seeds land on and that v16 does not mark", "",
         "| image | modules | seeds landing on the box | from how many different images | all seeds that reach this image agree on this box | classifier score of the box | detector said crack (v1) | box already a crack in v16 elsewhere in the image |", "|---|---|---|---|---|---|---|---|"]
    cand = []
    for j in tgt[np.argsort(-n)]:
        if crack[j]:
            continue
        b = img[j]
        tot = sum(len(votes[q]) for q in tgt if img[q] == b) + len(miss.get(b, []))
        agree = len(votes[j]) == tot
        cand.append((int(j), len(votes[j]), len({img[i] for i in votes[j]}), bool(agree)))
        L.append(f"| {stems[b][5:]} | {nmod[b]} | {len(votes[j])} | {len({img[i] for i in votes[j]})} | {'yes' if agree else f'no ({len(votes[j])} of {tot})'} | {s[j]:.2f} | {'yes' if v1[j] else ''} | "
                 f"{'yes' if crack[rof[b]].any() else ''} |")
    L.append("")
    open(os.path.join(OUT, "register_test.md"), "w").write("\n".join(L) + "\n")
    np.savez_compressed(os.path.join(OUT, "register_test.npz"), cand=np.array([c[0] for c in cand]), votes=np.array([c[1] for c in cand]), images=np.array([c[2] for c in cand]),
                        agree=np.array([c[3] for c in cand]))
    print("\n".join(L))


def stage_cross():
    """Do test frames show a roof that is also in the training images? Every training image with a labelled crack (and at most 40
    modules) is registered to every test image with at most 40 modules; its modules are carried into the test frame."""
    rows, stems, img, paths, box, rof = setup("train")
    Y = np.array([r["label"] == "crack" for r in rows])
    G = np.array([r["group"] for r in rows])
    trows, tstems, timg, tpaths, tbox, trof = setup("test")
    z = np.load(os.path.join(OUT, "tracks.npz"))
    crack = z["crack"]
    src = [i for i in range(len(stems)) if len(rof[i]) <= 40]
    dst = [i for i in range(len(tstems)) if len(trof[i]) <= 40]
    # thumbnails of both sets, to keep the 40 most similar training images per test image
    def th(ps):
        o = []
        for q in ps:
            g = cv2.resize(cv2.imread(q, cv2.IMREAD_GRAYSCALE), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            o.append((g - g.mean()) / (g.std() + 1e-6))
        return np.stack(o)
    A, B = th([paths[i] for i in src]), th([tpaths[i] for i in dst])
    corr = B @ A.T / A.shape[1]
    jobs = [(src[a], b) for k, b in enumerate(dst) for a in np.argsort(-corr[k])[:40]]
    with Pool(20) as p:
        out = p.map(_pair, [(paths[a], tpaths[b]) for a, b in jobs], chunksize=16)
    hits = {}                                                                           # test row -> [crack landings, normal landings]
    reg_img = {}
    for (a, b), r in zip(jobs, out):
        if r is None:
            continue
        reg_img.setdefault(b, set()).add(G[rof[a][0]])
        for i in rof[a]:
            pt = carry(r[0], box[i])
            if not (0 <= pt[0] < 1920 and 0 <= pt[1] < 1080):
                continue
            j = hit(pt, tbox, trof[b])
            if j >= 0:
                h = hits.setdefault(j, [0, 0])
                h[0 if Y[i] else 1] += 1
    L = ["# Training frames registered to test frames [labels of the training set carried into test frames]", "",
         f"Training images with at most 40 modules: {len(src)}; test images with at most 40 modules: {len(dst)}; pairs tried: {len(jobs):,}; registered: {sum(r is not None for r in out):,}; "
         f"test images that register to a training image: {len(reg_img)} (sites: {dict((g, sum(g in v for v in reg_img.values())) for g in sorted(set(G)))}).", "",
         "| test box | times a training CRACK module lands on it | times a training NORMAL module lands on it | crack decision in v16 |", "|---|---|---|---|"]
    for j, h in sorted(hits.items(), key=lambda kv: -kv[1][0]):
        if h[0] or crack[j]:
            L.append(f"| {tstems[timg[j]][5:]} idx {trows[j]['idx']} | {h[0]} | {h[1]} | {'yes' if crack[j] else ''} |")
    L += ["", f"Crack decisions of v16 that a training module lands on: {sum(1 for j in hits if crack[j])} of {int(crack.sum())}.", ""]
    open(os.path.join(OUT, "register_cross.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="train")
    a = ap.parse_args()
    {"train": stage_train, "test": stage_test, "cross": stage_cross}[a.stage]()
