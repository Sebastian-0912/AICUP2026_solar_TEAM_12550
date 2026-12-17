"""Are the hotspot decisions of upload v19 consistent across repeated IR TEST frames? (descriptive only: no labels, nothing is changed)

1. Whole images are compared by 64 x 52 gray thumbnails. A pair of images with a correlation >= 0.9 and the same size is a candidate.
2. Boxes of a candidate pair are matched by position (mutual best overlap, IoU >= 0.5). A pair is 'the same view' if at least 80% of the
   boxes of the image with fewer boxes are matched.
3. Matched boxes are chained into tracks (one track = one physical panel seen in several frames).
Per track: is the v19 decision the same in every frame, how far apart are the four-score means, and what would a majority vote change.
Outputs: outputs/test_clusters/consistency.md, consistency_tracks.csv, consistency_gray_mixed.jpg (one row = one gray track with mixed decisions)
Usage: python analysis/test_consistency.py
"""
import csv, glob, json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr_bench import OUT as DR, ROOT
from emb_io import meta

OUT = os.path.join(ROOT, "outputs/test_clusters")
os.makedirs(OUT, exist_ok=True)
M = meta("IR_test")
key = np.array([m["key"] for m in M])
keys, img = np.unique(key, return_inverse=True)
colour = np.array([m["colour"] for m in M])
box = np.array([m["box"] for m in M], np.float32)
S = np.load(os.path.join(DR, "test_scores.npz"))
te4 = (S["res"] + S["dino"] + S["hand_J"] + S["net_E4"]) / 4
v11 = json.load(open(sorted(glob.glob(os.path.join(ROOT, "submissions/*_v11_*.json")))[0], encoding="utf-8"))
lab = np.array([v11[m["key"].replace("\\\\", "/")][m["idx"]]["label"] for m in M])
hot = (lab == "hotspot") | ((lab == "solar_panel") & (te4 >= 0.18))                      # the hotspots of upload v19
rows_of = [np.nonzero(img == i)[0] for i in range(len(keys))]
icol = np.array([colour[r][0] for r in rows_of])

th, shape, small = [], [], []
for k in keys:
    g = cv2.imread(os.path.join(ROOT, "data", k), cv2.IMREAD_GRAYSCALE)
    shape.append(g.shape)
    s = cv2.resize(g, (64, 52), interpolation=cv2.INTER_AREA).astype(np.float32)
    small.append(s)
    th.append((s.ravel() - s.mean()) / (s.std() + 1e-6))
th = np.stack(th)
corr = th @ th.T / th.shape[1]


def iou(a, b):
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ar = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-6)


par = np.arange(len(M))


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


cand = same = exact = 0
in_pair = np.zeros(len(keys), bool)
for a, b in zip(*np.nonzero(np.triu(corr >= 0.9, 1))):
    if shape[a] != shape[b]:
        continue
    cand += 1
    ra, rb = rows_of[a], rows_of[b]
    o = iou(box[ra], box[rb])
    ja, jb = o.argmax(1), o.argmax(0)
    ok = (jb[ja] == np.arange(len(ra))) & (o.max(1) >= 0.5)
    if ok.sum() < 0.8 * min(len(ra), len(rb)):
        continue
    same += 1
    exact += float(np.abs(small[a] - small[b]).mean()) < 1.0
    in_pair[a] = in_pair[b] = True
    for i in np.nonzero(ok)[0]:
        par[find(ra[i])] = find(rb[ja[i]])
root = np.array([find(a) for a in range(len(M))])
_, tr, n_in = np.unique(root, return_inverse=True, return_counts=True)
L = ["# Consistency of the v19 hotspot decisions across repeated IR test frames [test, no labels: descriptive only]", "",
     f"Image pairs with thumbnail correlation >= 0.9 and the same size: {cand:,}. Of these, the same view (>= 80% of the boxes match by position): {same:,} "
     f"({exact:,} of them near-identical pictures: mean difference of the thumbnails below 1 gray level).", "",
     "| images | all | in a same-view pair | panels | panels in a track of 2 or more frames | v19 hotspots | v19 hotspots in such a track |", "|---|---|---|---|---|---|---|"]
multi = n_in[tr] > 1
for name, m in (("gray", ~icol), ("false colour", icol), ("all", np.ones(len(keys), bool))):
    pm = m[img]
    L.append(f"| {name} | {m.sum()} | {(in_pair & m).sum()} | {pm.sum():,} | {(multi & pm).sum():,} | {int(hot[pm].sum())} | {int((hot & multi & pm).sum())} |")
out = []
for t in np.nonzero(n_in > 1)[0]:
    r = np.nonzero(tr == t)[0]
    out.append(dict(track=int(t), frames=len(r), hot=int(hot[r].sum()), colour=bool(colour[r][0]), lo=float(te4[r].min()), hi=float(te4[r].max()), mean=float(te4[r].mean()), sd=float(te4[r].std()),
                    rows=r))
L += ["", "## Tracks (one physical panel seen in 2 or more frames)", "",
      "| images | tracks | frames per track (median, largest) | never a hotspot | always a hotspot | mixed | panels in mixed tracks: hotspot / not | spread of the four-score mean inside a track (median, 90%, largest) |", "|---|---|---|---|---|---|---|---|"]
for name, sel in (("gray", [o for o in out if not o["colour"]]), ("false colour", [o for o in out if o["colour"]]), ("all", out)):
    if not sel:
        L.append(f"| {name} | 0 | | | | | | |")
        continue
    fr = np.array([o["frames"] for o in sel])
    h = np.array([o["hot"] for o in sel])
    sp = np.array([o["hi"] - o["lo"] for o in sel])
    mix = (h > 0) & (h < fr)
    L.append(f"| {name} | {len(sel):,} | {np.median(fr):.0f}, {fr.max()} | {(h == 0).sum():,} | {(h == fr).sum()} | {mix.sum()} | {h[mix].sum()} / {(fr - h)[mix].sum()} | "
             f"{np.median(sp):.3f}, {np.quantile(sp, 0.9):.3f}, {sp.max():.3f} |")
L += ["", "## Is a track really one physical panel? (check without labels)", "",
      "If a track is one panel, a frame with a clear hotspot score (0.5 or more) should have high scores in the other frames too.", "",
      "| images | tracks whose highest four-score mean is 0.5 or more | other frames of these tracks | of them with a score of 0.18 or more | median score of the other frames |", "|---|---|---|---|---|"]
for name, sel in (("gray", [o for o in out if not o["colour"]]), ("false colour", [o for o in out if o["colour"]])):
    oth = np.concatenate([np.sort(te4[o["rows"]])[:-1] for o in sel if o["hi"] >= 0.5] or [np.zeros(0)])
    L.append(f"| {name} | {sum(o['hi'] >= 0.5 for o in sel)} | {len(oth)} | {(oth >= 0.18).sum()} ({(oth >= 0.18).mean() if len(oth) else 0:.0%}) | {np.median(oth) if len(oth) else 0:.3f} |")
L += ["", f"## What a shared decision per track would change (v19 marks {int(hot.sum()):,} hotspots)", "",
      "| images | rule for a track | hotspots added | hotspots removed |", "|---|---|---|---|"]
for name, sel in (("gray", [o for o in out if not o["colour"]]), ("false colour", [o for o in out if o["colour"]])):
    fr = np.array([o["frames"] for o in sel])
    h = np.array([o["hot"] for o in sel])
    mix = (h > 0) & (h < fr)
    mean_dec = np.array([o["mean"] >= 0.18 for o in sel])
    v11hot = np.array([(lab[o["rows"]] == "hotspot").any() for o in sel])
    mean_add = int(sum(int((~hot[o["rows"]]).sum()) for o, d, v in zip(sel, mean_dec, v11hot) if d and not v))
    mean_del = int(sum(int((hot[o["rows"]] & (lab[o["rows"]] != "hotspot")).sum()) for o, d in zip(sel, mean_dec) if not d))
    L += [f"| {name} | majority of its frames (ties unchanged) | {int((fr - h)[mix & (2 * h > fr)].sum())} | {int(h[mix & (2 * h < fr)].sum())} |",
          f"| {name} | hotspot in any frame -> hotspot in every frame | {int((fr - h)[mix].sum())} | 0 |",
          f"| {name} | mean of the four-score means of its frames >= 0.18 (hotspots of v11 are kept) | {mean_add} | {mean_del} |"]
gm = sorted([o for o in out if not o["colour"] and 0 < o["hot"] < o["frames"]], key=lambda o: -o["frames"])
L += ["", "Gray mixed tracks: " + "; ".join(f"{o['frames']} frames, {o['hot']} marked, score {o['lo']:.2f} to {o['hi']:.2f}" for o in gm) + ".", ""]
crop = np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))["crop"]
sheet = []
for o in gm[:10]:                                                                       # the 10 longest gray mixed tracks, up to 24 frames each
    tiles = []
    for j in o["rows"][np.argsort(-te4[o["rows"]])][:24]:
        t = cv2.cvtColor(cv2.resize(crop[j], (96, 96), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        if hot[j]:
            cv2.rectangle(t, (0, 0), (95, 95), (224, 125, 37), 3)                       # blue frame = hotspot in v19
        cv2.putText(t, f"{te4[j]:.2f}", (4, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    sheet.append(np.hstack(tiles + [np.zeros((96, 96, 3), np.uint8)] * (24 - len(tiles))))
cv2.imwrite(os.path.join(OUT, "consistency_gray_mixed.jpg"), np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 88])
open(os.path.join(OUT, "consistency.md"), "w").write("\n".join(L) + "\n")
with open(os.path.join(OUT, "consistency_tracks.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["track", "image", "idx", "false_colour", "v19_hotspot", "four_score_mean"])
    for o in out:
        for j in o["rows"]:
            w.writerow([o["track"], M[j]["key"], M[j]["idx"], int(colour[j]), int(hot[j]), f"{te4[j]:.4f}"])
print("\n".join(L))
