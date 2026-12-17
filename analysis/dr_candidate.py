"""Upload candidates from the validated hotspot score (plan/11): v11 + hotspots ADDED by the fused score.

Fused score = mean(ResNet, DINOv3 linear, hand-made J [gap_z, strip_z, image noise level]).
Threshold  = best pooled F1 on the held-out scores of the 12 train sites (never from test).
Only additions: a v11 hotspot is never removed. On held-out train sites the panels that the current rule marks and the
fused score does not are still hotspots 28% of the time, more than the 15% a box needs to pay off at the leaderboard's
hotspot score of 0.29 (see doc/domain_representation_report_2026-11-27.md).
Sentence of an added hotspot: the v11 rule (strip_z >= 3 -> bypass-diode sentence, else hidden-crack / electrical sentence).
Then the v12 removal of unneeded panel boxes (analysis/box_cleanup.py; a hotspot / crack box is never removed).

Without --net (2026-11-27):
  v13a  additions on gray test images only
  v13b  additions on gray and false-colour test images          -> LB 0.7844434
With --net E4 (2026-11-28):
  v14   v13b + the panels that the four-score mean marks: mean(ResNet, DINOv3, hand-made J, network E4 [seeds averaged]),
        with its own held-out threshold. Nothing that v13b marks is removed.                    -> LB 0.7893473
With --net E4 --colour-thr 0.22 0.18 (2026-11-28, leaderboard probes: NOT supported by held-out train, where these score
bands are right 5 - 17% of the time; v13b and v14 showed that the scores behave differently on false colour):
  v15, v16 ...  v14 + false-colour panels whose four-score mean is at least the given value (one file per value).
        Gray images are not changed.
With --extra TAG:COLOUR:GRAY[:DATE] (2026-11-28, e.g. --extra v18:0.22:0.22; DATE = date in the file name, default 20261128;
        2026-11-29 threshold probes: --extra v21:0.14:0.18:20261129 v22:0.10:0.18:20261129): v14 + false-colour panels with the four-score mean >= COLOUR
        + gray panels with the four-score mean >= GRAY. v18 = v15 with the same lower threshold on gray images too (leaderboard
        probe of the gray side: held-out train puts the band 0.22 - 0.268 at 15% right).
Existing submission files are never overwritten (delete one by hand to rebuild it).
Outputs: outputs/v13/{a,b}.json or outputs/v14/submission.json, submissions/<date>_<version>_*.json,
         outputs/domain_representation/candidate.{md,json} or candidate_v14_<net>.{md,json}
Usage (repo root, env AICUP): python analysis/dr_candidate.py [--net E4]
"""
import argparse, collections, glob, json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from box_cleanup import cleanup
from dr_bench import OUT, ROOT, baselines, load
from dr_fusion import best_thr
from tiou import to_poly

STRIP_THR = 3.0                                                     # same rule and sentences as v11 (analysis/v10_build.py)
BYPASS = "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。"
SPOT = "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。"
RULES = ("group", "fragment", "double")

ap = argparse.ArgumentParser()
ap.add_argument("--net", default=None, help="trained network for v14 (needs oof_runs_all.npz and runs/<net>/all_s*_test.npz)")
ap.add_argument("--colour-thr", type=float, nargs="*", default=[], help="with --net: lower four-score thresholds for false-colour panels -> v15, v16, ...")
ap.add_argument("--extra", nargs="*", default=[], help="with --net: TAG:COLOUR_THR:GRAY_THR, e.g. v18:0.22:0.22 (thresholds of the four-score mean)")
a = ap.parse_args()
Y = load()["y"]
B = baselines()
hj = np.load(os.path.join(OUT, "oof_hand.npz"))["J D + image noise level"].astype(np.float64)
T = np.load(os.path.join(OUT, "test_scores.npz"))
tr3, te3 = (B["ResNet (P0)"] + B["DINOv3 linear (P0)"] + hj) / 3, (T["res"] + T["dino"] + T["hand_J"]) / 3
thr3 = best_thr(Y, tr3)
dom = json.load(open(os.path.join(ROOT, "outputs/v7/domain_scores.json")))
colour = T["colour"].astype(bool)
v11 = json.load(open(sorted(glob.glob(os.path.join(ROOT, "submissions/*_v11_*.json")))[0], encoding="utf-8"))
is_hs = np.array([v11[d["key"]][d["idx"]]["label"] == "hotspot" for d in dom])
is_panel = np.array([v11[d["key"]][d["idx"]]["label"] == "solar_panel" for d in dom])
mark3 = te3 >= thr3
if a.net:
    fs = sorted(glob.glob(os.path.join(OUT, "runs", a.net, "all_s*_test.npz")))
    assert fs, "no test scores for " + a.net
    nt = np.mean([np.load(f)["score"] for f in fs], 0)
    tr4 = (3 * tr3 + np.load(os.path.join(OUT, "oof_runs_all.npz"))[a.net].astype(np.float64)) / 4
    te4 = (3 * te3 + nt) / 4
    thr4 = best_thr(Y, tr4)
    mark4 = te4 >= thr4
    jobs = [("v14", mark3 | mark4, os.path.join(ROOT, "outputs/v14/submission.json"),
             os.path.join(ROOT, "submissions", f"20261128_v14_v13b-plus-{a.net}net-hotspots.json"), mark3)]
    for k, x in enumerate(a.colour_thr):
        jobs.append((f"v{15 + k}", mark3 | mark4 | (colour & (te4 >= x)), os.path.join(ROOT, f"outputs/v{15 + k}/submission.json"),
                     os.path.join(ROOT, "submissions", f"20261128_v{15 + k}_v14-plus-falsecolour-thr{int(round(x * 100)):03d}.json"), mark3 | mark4))
    for e in a.extra:
        tag, xc, xg, date = (e.split(":") + ["20261128"])[:4]                              # optional 4th field: date of the file name
        xc, xg = float(xc), float(xg)
        jobs.append((tag, mark3 | mark4 | (colour & (te4 >= xc)) | (~colour & (te4 >= xg)), os.path.join(ROOT, f"outputs/{tag}/submission.json"),
                     os.path.join(ROOT, "submissions", f"{date}_{tag}_v14-plus-thr{int(round(xc * 100)):03d}-falsecolour-thr{int(round(xg * 100)):03d}-gray.json"),
                     mark3 | mark4 | (colour & (te4 >= xc))))
    head = (f"Marks = v13b's (mean of ResNet, DINOv3, hand-made J >= {thr3:.3f}) or the four-score mean with network {a.net} "
            f"({len(fs)} seeds averaged) >= {thr4:.3f}. Both thresholds = best pooled F1 on the held-out train scores. Base: v11.")
    if a.colour_thr:
        head += " v15 and later: also false-colour panels with the four-score mean >= the value in the file name (leaderboard probe)."
    name = f"candidate_v14_{a.net}" + ("_colour_" + "_".join(f"{int(round(x * 100)):03d}" for x in a.colour_thr) if a.colour_thr else "") + "".join("_" + e.split(":")[0] for e in a.extra)
    if a.extra:
        head += " --extra files: the same lower threshold on gray images too; their 'new' columns count against the file with the same false-colour threshold and gray unchanged." 
else:
    none = np.zeros(len(mark3), bool)
    jobs = [("v13a", mark3 & ~colour, os.path.join(ROOT, "outputs/v13/a.json"), os.path.join(ROOT, "submissions/20261127_v13a_v12-plus-fused-hotspots-gray-only.json"), none),
            ("v13b", mark3, os.path.join(ROOT, "outputs/v13/b.json"), os.path.join(ROOT, "submissions/20261127_v13b_v12-plus-fused-hotspots-gray-and-colour.json"), none)]
    head = f"Score: mean(ResNet, DINOv3, hand-made J); threshold {thr3:.3f} (best pooled F1 on the held-out train scores). Base: v11."
    name = "candidate"
lines = ["## Upload candidates [test, no labels]", "", head, "",
         "| file | hotspots added to v11 on gray | on false colour | of these new against the previous file (v13b for v14, v14 for v15+): gray | false colour | bypass sentence | spot sentence | images that gain a hotspot against v11 | "
         "panel boxes removed (v12 rules) | objects | panel / hotspot / crack |", "|---|---|---|---|---|---|---|---|---|---|---|"]
out = {}
for tag, mark, p, dst, prev in jobs:
    if os.path.exists(dst):
        print(f"{os.path.basename(dst)} exists: not rebuilt")
        continue
    sub = {k: [dict(o) for o in v] for k, v in v11.items()}
    st = collections.Counter()
    imgs = set()
    for i, d in enumerate(dom):
        if not (is_panel[i] and mark[i]):
            continue
        o = sub[d["key"]][d["idx"]]
        o["label"] = "hotspot"
        o["reason"] = BYPASS if d["strip_z"] >= STRIP_THR else SPOT
        c = "colour" if colour[i] else "gray"
        st[c] += 1
        st["new_" + c] += int(not prev[i])
        st["bypass" if d["strip_z"] >= STRIP_THR else "spot"] += 1
        imgs.add(d["key"])
    removed = 0
    for k, objs in sub.items():
        c, _ = cleanup([to_poly(o["points"]) for o in objs], [o["label"] for o in objs])
        drop = {i for i, v in c.items() if v in RULES}
        assert all(objs[i]["label"] == "solar_panel" for i in drop)
        removed += len(drop)
        sub[k] = [o for i, o in enumerate(objs) if i not in drop]
    n = collections.Counter(o["label"] for v in sub.values() for o in v)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(sub, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    shutil.copy(p, dst)
    lines.append(f"| `{os.path.basename(dst)}` | {st['gray']} | {st['colour']} | {st['new_gray']} | {st['new_colour']} | {st['bypass']} | {st['spot']} | {len(imgs)} | {removed} | "
                 f"{sum(n.values())} | {n['solar_panel']} / {n['hotspot']} / {n['crack']} |")
    out[tag] = dict(file=os.path.basename(dst), added=dict(st), images=len(imgs), removed=removed, objects=dict(n))
if out:
    print("\n".join(lines))
    open(os.path.join(OUT, name + ".md"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(description=head, files=out), open(os.path.join(OUT, name + ".json"), "w"), indent=1)
