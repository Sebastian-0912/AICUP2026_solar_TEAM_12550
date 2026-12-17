"""Repeated scenes among the EO test images, and what the current crack decisions look like across the copies (check only).

Same procedure as analysis/test_consistency.py for IR: two images are candidates if their gray thumbnails (64 x 36) correlate at
0.9 or more; their boxes are matched by position (mutual best, IoU >= 0.5); the pair counts if at least 80% of the boxes of the image
with fewer boxes match; matched boxes are chained into tracks (one track = one physical module seen in several images). A track is
kept only if no image holds two of its boxes and the box shapes agree (width-to-height ratio within a factor 1.5).
Rows = the test rows of outputs/crops/EO/index.csv (v1 boxes; same order as the objects of submission v11 for that image).
Outputs: outputs/crack_bench/tracks.npz (track id per test row, -1 = none), tracks.md
Usage (repo root, env AICUP): python analysis/ck_tracks.py
"""
import csv, glob, json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ck_resnet import OUT, ROOT, rows_of


def main():
    te = rows_of("test")
    stems, img = np.unique([r["stem"] for r in te], return_inverse=True)
    box = np.array([[float(r[k]) for k in ("x0", "y0", "x1", "y1")] for r in te], np.float32)
    v11 = json.load(open(sorted(glob.glob(os.path.join(ROOT, "submissions/*_v11_*.json")))[0], encoding="utf-8"))
    lab, bad = [], 0
    for r in te:
        o = v11[f"test/EO/image/{r['stem']}.jpg"][int(r["idx"])]
        p = np.array(o["points"], float)
        bad += not (p[:, 0].min() >= float(r["x0"]) - 1.5 and p[:, 0].max() <= float(r["x1"]) + 1.5 and p[:, 1].min() >= float(r["y0"]) - 1.5 and p[:, 1].max() <= float(r["y1"]) + 1.5)
        lab.append(o["label"])
    lab = np.array(lab)
    crack = lab == "crack"
    print("rows", len(te), "images", len(stems), "crack rows (v11 = v16)", int(crack.sum()), "; rows whose v11 outline is not inside the crop box:", bad)
    sc = {(r["stem"], r["idx"]): float(r["score"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/crack_cls/test_scores.csv")))}
    s = np.array([sc[(r["stem"], r["idx"])] for r in te])
    th = []
    for st in stems:
        g = cv2.resize(cv2.imread(os.path.join(ROOT, "data/test/EO/image", st + ".jpg"), cv2.IMREAD_GRAYSCALE), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        th.append((g - g.mean()) / (g.std() + 1e-6))
    th = np.stack(th)
    corr = th @ th.T / th.shape[1]
    rows_of_img = [np.nonzero(img == i)[0] for i in range(len(stems))]

    def iou(a, b):
        x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
        x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        ar = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
        return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-6)
    par = np.arange(len(te))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    pairs, in_pair = 0, np.zeros(len(stems), bool)
    for a, b in zip(*np.nonzero(np.triu(corr >= 0.9, 1))):
        ra, rb = rows_of_img[a], rows_of_img[b]
        o = iou(box[ra], box[rb])
        ja, jb = o.argmax(1), o.argmax(0)
        ok = (jb[ja] == np.arange(len(ra))) & (o.max(1) >= 0.5)
        if ok.sum() < 0.8 * min(len(ra), len(rb)):
            continue
        pairs += 1
        in_pair[a] = in_pair[b] = True
        for i in np.nonzero(ok)[0]:
            par[find(ra[i])] = find(rb[ja[i]])
    root = np.array([find(a) for a in range(len(te))])
    _, tr, n_in = np.unique(root, return_inverse=True, return_counts=True)
    aspect = (box[:, 2] - box[:, 0]) / np.maximum(box[:, 3] - box[:, 1], 1)
    track = np.full(len(te), -1)
    kept = []
    for t in np.nonzero(n_in > 1)[0]:
        r = np.nonzero(tr == t)[0]
        if len(set(img[r])) == len(r) and aspect[r].max() / aspect[r].min() <= 1.5:
            track[r] = len(kept)
            kept.append(r)
    np.savez_compressed(os.path.join(OUT, "tracks.npz"), track=track, crack=crack, img=img)
    L = ["# Repeated scenes among the EO test images, and the current crack decisions across copies [test, no labels: check only]", "",
         f"{len(te):,} boxes in {len(stems)} EO test images. Image pairs that show the same view: {pairs:,}; images in such a pair: {int(in_pair.sum())}. "
         f"Repeated modules (tracks): {len(kept):,}, covering {int((track >= 0).sum()):,} boxes. Current crack boxes (v16): {int(crack.sum())}, of them in a track: {int((crack & (track >= 0)).sum())}.", "",
         "Check that a track is one module: tracks whose highest classifier score is 0.9 or more: other frames with a score of 0.5 or more: "
         + (lambda o: f"{int((o >= .5).sum())} of {len(o)}")(np.concatenate([np.sort(s[r])[:-1] for r in kept if s[r].max() >= 0.9] or [np.zeros(0)])) + ".", "",
         "## Repeated modules with at least one crack decision or one classifier score of 0.5 or more", "",
         "| frames | marked crack in v16 | classifier score: lowest / median / highest | scores of the frames NOT marked | modules per image | images (file numbers) |", "|---|---|---|---|---|---|"]
    rows = [r for r in kept if crack[r].any() or (s[r] >= 0.5).any()]
    for r in sorted(rows, key=lambda r: (-int(crack[r].sum()), -len(r))):
        L.append(f"| {len(r)} | {int(crack[r].sum())} | {s[r].min():.2f} / {np.median(s[r]):.2f} / {s[r].max():.2f} | {', '.join(f'{v:.2f}' for v in np.sort(s[r][~crack[r]])[::-1][:12])} | "
                 f"{int(np.median([len(rows_of_img[i]) for i in img[r]]))} | {', '.join(sorted(stems[i][5:] for i in img[r])[:16])}{' ...' if len(r) > 16 else ''} |")
    single = np.nonzero(crack & (track < 0))[0]
    L += ["", f"Crack boxes of v16 outside any track: {len(single)}: " + ", ".join(f"{te[i]['stem'][5:]} (score {s[i]:.2f}, {len(rows_of_img[img[i]])} modules)" for i in single) + ".", ""]
    n_phys = len({track[i] for i in np.nonzero(crack & (track >= 0))[0]}) + len(single)
    L += [f"The {int(crack.sum())} crack boxes of v16 are {n_phys} different physical modules (tracks counted once).", ""]
    open(os.path.join(OUT, "tracks.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
