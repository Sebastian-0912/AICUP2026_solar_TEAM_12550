"""Crack candidates: frames of an already found cracked module that the classifier missed, added when two independent signs agree.

Rule (declared after the training checks, before building):
  A panel box of an EO test image becomes 'crack' if
  1. geometry   a crack decision of v16 in ANOTHER frame lands on it when the two frames are registered (analysis/ck_multiview.py pairs:
                ORB + RANSAC homography, at least 40 inliers, visible masks fit with IoU >= 0.85; images with at most 40 modules), and
  2. appearance the frozen DINOv3 classifier averaged over 10 views of the crop (analysis/ck_eval.py 'D tta') gives 0.5 or more, and
  3. the frame is not on a roof of the training set (analysis/roof_match.py): there the training labels show that 'crack' can follow
     what a frame shows (the dark blob of the G07 roof), so nothing is carried over.
  Sentence: the one the landing crack decisions carry.
Training support: a labelled crack module carried into another frame lands on a module labelled crack in 100% / 99.1% / 100% of the
cases (G01 / G04 / G07, similar frames) and in 94% over all frames of G01; DINOv3 with view averaging ranks the cracks of an unseen
site with AP 0.88 (G04) at test scale.
Files: crack additions on top of v16 (v33), of v29 (v34), of v32 (v35); v36 = v34 without the hotspot marks on the G07 roof, where the
training set has 58 thermal images and no hotspot label.
--min-frames 2 is the rule as the training labels alone select it (analysis/ck_rule_train.py): the crack decisions of at least TWO
other frames must land on the box. On training data a held-out classifier's false alarms then spread to 0 further modules (8 with
one frame), and the share of missed frames recovered stays the same (44% against 45%). Files v38 (on v16), v39 (on v29), v40 (on v32).
With --min-frames 2 also v41 = v38 without the crack boxes in far views (images with more than 40 modules): the training set has no
crack label in its 249 far-view images, and the test boxes there show scattered white dots (dirt-like), not the marks of training cracks.
Outputs: outputs/crack_bench/candidates.md, submissions/20261130_v33.. (never overwritten); with --min-frames 2: candidates_2frames.*
Usage (repo root, env AICUP): python analysis/cand_crack.py [--min-frames 2]
"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_register as R
import sub_build as sb
from ck_resnet import OUT, ROOT


def main(need=1):
    tag = "" if need == 1 else f"_{need}frames"
    rows, stems, img, paths, box, rof = R.setup("test")
    crack = np.load(os.path.join(OUT, "tracks.npz"))["crack"]
    z = np.load(os.path.join(OUT, "mv_pairs.npz"))
    T = np.load(os.path.join(OUT, "test.npz"))
    d = T["D tta"]
    rs = np.load(os.path.join(OUT, "roof_sites.npz"))
    known = {int(b): str(g) for b, g in zip(rs["test_img"], rs["site"])}
    v11 = sb.scores()["v11"]
    key = lambda i: f"test/EO/image/{rows[i]['stem']}.jpg"
    pairs = {}
    for a, b, h in zip(z["a"], z["b"], z["H"]):
        pairs[(int(a), int(b))] = h
        pairs[(int(b), int(a))] = np.linalg.inv(h)
    seeds = [int(i) for i in np.nonzero(crack)[0] if len(rof[img[i]]) <= 40 and int(img[i]) not in known]
    land = {}
    for (a, b), h in pairs.items():
        if b in known:
            continue
        for i in seeds:
            if img[i] != a:
                continue
            pt = R.carry(h, box[i])
            if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                j = R.hit(pt, box, rof[b])
                if j >= 0 and not crack[j]:
                    land.setdefault(j, []).append(i)
    add = {}
    L = ["# Crack candidates: missed frames of a cracked module [test, no labels]", "",
         f"Seeds: {len(seeds)} crack decisions of v16 in images with at most 40 modules on roofs outside the training set. Unmarked boxes that a seed lands on: {len(land)}.", "",
         "| image | seed frames landing on the box | DINOv3 view-averaged score | first classifier (v04) | ResNet, 5 seeds x 4 flips | added |", "|---|---|---|---|---|---|"]
    import csv
    sc = {(r["stem"], r["idx"]): float(r["score"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/crack_cls/test_scores.csv")))}
    for j, ss in sorted(land.items(), key=lambda kv: -len(kv[1])):
        ok = d[j] >= 0.5 and len({int(img[i]) for i in ss}) >= need
        if ok:
            sent = {v11[key(i)][int(rows[i]["idx"])]["reason"] for i in ss}
            assert len(sent) == 1
            add[(key(j), int(rows[j]["idx"]))] = sent.pop()
        L.append(f"| {stems[img[j]][5:]} | {len({int(img[i]) for i in ss})} | {d[j]:.2f} | {sc[(rows[j]['stem'], rows[j]['idx'])]:.2f} | {T['Rf'][j]:.2f} | {'yes' if ok else 'no'} |")
    L += ["", f"**Added: {len(add)} boxes** (v16 has {int(crack.sum())} crack boxes).", ""]
    assert sb.reproduces_v16()
    m16 = sb.v16_mark()[0]
    s = sb.scores()
    sub33 = sb.build(m16, crack_add=add)

    def patch(path):
        """the same crack additions applied to an existing submission file (objects found by their outline)"""
        sub = json.load(open(path, encoding="utf-8"))
        n = 0
        for (k, i), sent in add.items():
            pts = v11[k][i]["points"]
            o = [q for q in sub[k] if q["points"] == pts]
            assert len(o) == 1 and o[0]["label"] == "solar_panel", (k, i, len(o))
            o[0]["label"], o[0]["reason"] = "crack", sent
            n += 1
        return sub
    f16 = sorted(glob.glob(os.path.join(ROOT, "submissions/*_v16_*.json")))[0]
    same = sb.text(patch(f16)) == sb.text(sub33)
    L += [f"Check: adding the boxes inside the builder and adding them to the finished v16 file give the same file: {same}.", ""]
    V = ("v33", "v34", "v35") if need == 1 else ("v38", "v39", "v40")
    files = [(V[0], f"20261130_{V[0]}_v16-plus-crack-multiview{tag}.json", sub33, "v16 + crack additions")]
    f29 = sorted(glob.glob(os.path.join(ROOT, "submissions/*_v29_*.json")))[0]
    f32 = sorted(glob.glob(os.path.join(ROOT, "submissions/*_v32_*.json")))[0]
    sub34 = patch(f29)
    files.append((V[1], f"20261130_{V[1]}_v29-plus-crack-multiview{tag}.json", sub34, "v29 (DINOv3 view averaging for hotspots) + crack additions"))
    files.append((V[2], f"20261130_{V[2]}_v32-plus-crack-multiview{tag}.json", patch(f32), "v32 (v29 + inverse Ironbow table) + crack additions"))
    sub36 = json.loads(sb.text(sub34))
    g07 = {f"test/IR/image/{stems[b]}.jpg" for b, g in known.items() if g == "G07"}
    rem = 0
    for k in g07:
        for o in sub36.get(k, []):
            if o["label"] == "hotspot":
                o["label"] = "solar_panel"
                o.pop("reason", None)
                rem += 1
    if need == 1:
        files.append(("v36", "20261130_v36_v34-minus-hotspots-on-G07-roof.json", sub36, f"v34 without the {rem} hotspot marks on the {len(g07)} thermal test images of the G07 roof"))
    if need == 2:
        far = [(key(i), int(rows[i]["idx"])) for i in np.nonzero(crack)[0] if len(rof[img[i]]) > 40]
        sub41 = sb.build(m16, crack_add=add, crack_del=far)
        nd = sum(a_ != b_ for k in sub33 for a_, b_ in zip(sub33[k], sub41[k])) + sum(abs(len(sub33[k]) - len(sub41[k])) for k in sub33)
        L += [f"Far-view crack boxes of v16 (more than 40 modules in the image): {len(far)} in images " + ", ".join(sorted(k[19:-4] for k, _ in far)) + f". v41 differs from v38 in {nd} objects.", ""]
        files.append(("v41", "20261130_v41_v38-minus-far-view-cracks.json", sub41, f"v38 without the {len(far)} crack boxes in far views"))

        def unfar(sub):
            """the far-view crack boxes of an existing file back to solar_panel (objects found by their outline)"""
            sub = json.loads(sb.text(sub))
            for k, i in far:
                o = [q for q in sub[k] if q["points"] == v11[k][i]["points"]]
                assert len(o) == 1 and o[0]["label"] == "crack", (k, i)
                o[0]["label"] = "solar_panel"
                o[0].pop("reason", None)
            return sub
        assert sb.text(unfar(sub33)) == sb.text(sub41)                                  # relabelling the finished file = building it
        files.append(("v42", "20261201_v42_v41-plus-dino-tta-G9-hotspots.json", unfar(sub34), "v41 crack boxes + the hotspots of v29 (DINOv3 view averaging)"))
        files.append(("v43", "20261201_v43_v41-plus-dino-tta-G9-ironbow-hotspots.json", unfar(patch(f32)), "v41 crack boxes + the hotspots of v32 (v29 + inverse Ironbow table)"))
    L += ["## Files", "", "| file | content | objects (panel / hotspot / crack) |", "|---|---|---|"]
    for ver, name, sub, what in files:
        n = sb.counts(sub)
        sb.write(sub, name, os.path.join(ROOT, "outputs", ver))
        L.append(f"| `{name}` | {what} | {sum(n.values()):,} ({n['solar_panel']:,} / {n['hotspot']:,} / {n['crack']}) |")
    L.append("")
    open(os.path.join(OUT, f"candidates{tag}.md"), "w").write("\n".join(L) + "\n")
    np.savez_compressed(os.path.join(OUT, f"candidates{tag}.npz"), add=np.array([[k, i] for (k, i) in add], dtype=object), allow_pickle=True)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-frames", type=int, default=1)
    main(ap.parse_args().min_frames)
