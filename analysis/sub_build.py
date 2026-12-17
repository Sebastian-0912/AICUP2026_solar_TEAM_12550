"""Shared builder for upload candidates that only change which IR panels are marked as hotspots.

Same steps as analysis/dr_candidate.py: start from v11, relabel the marked panels (never remove a v11 hotspot), give each added
hotspot the v11 rule sentence, then the v12 removal of unneeded panel boxes. `scores()` returns the stored scores of the four
branches on the held-out train panels and on the test boxes; `v16_mark()` is the rule of the current best upload (v16):
three-score mean >= its held-out threshold, or four-score mean >= its held-out threshold, or (false colour) four-score mean >= 0.18.
`write()` never overwrites an existing submission file.
"""
import glob, json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from box_cleanup import cleanup
from dr_bench import OUT as DR, ROOT, baselines, load
from dr_fusion import best_thr
from tiou import to_poly

STRIP_THR = 3.0
BYPASS = "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。"
SPOT = "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。"
RULES = ("group", "fragment", "double")
FC_THR = 0.18
_S = {}


def scores():
    """-> dict: Y, G; held-out train R, D, J, E4; test r, d, j, e4; colour, dom, v11, is_hs, is_panel, img (test image index)"""
    if not _S:
        D_ = load()
        B = baselines()
        T = np.load(os.path.join(DR, "test_scores.npz"))
        dom = json.load(open(os.path.join(ROOT, "outputs/v7/domain_scores.json")))
        v11 = json.load(open(sorted(glob.glob(os.path.join(ROOT, "submissions/*_v11_*.json")))[0], encoding="utf-8"))
        lab = np.array([v11[d["key"]][d["idx"]]["label"] for d in dom])
        _S.update(Y=D_["y"], G=D_["g"], R=B["ResNet (P0)"], D=B["DINOv3 linear (P0)"], J=np.load(os.path.join(DR, "oof_hand.npz"))["J D + image noise level"].astype(np.float64),
                  E4=np.load(os.path.join(DR, "oof_runs_all.npz"))["E4"].astype(np.float64), r=T["res"].astype(np.float64), d=T["dino"].astype(np.float64), j=T["hand_J"].astype(np.float64),
                  e4=np.mean([np.load(f)["score"] for f in sorted(glob.glob(os.path.join(DR, "runs/E4/all_s*_test.npz")))], 0).astype(np.float64),
                  colour=T["colour"].astype(bool), dom=dom, v11=v11, is_hs=lab == "hotspot", is_panel=lab == "solar_panel",
                  img=np.unique([d["key"] for d in dom], return_inverse=True)[1])
    return _S


def rule_marks(R, D, J, E4, r, d, j, e4, colour):
    """the v16 rule with any four branches: thresholds from the held-out train scores, false colour additionally >= 0.18
    -> (marks on the test boxes, three-score threshold, four-score threshold, test four-score mean)"""
    Y = scores()["Y"]
    tr3, te3 = (R + D + J) / 3, (r + d + j) / 3
    tr4, te4 = (3 * tr3 + E4) / 4, (3 * te3 + e4) / 4
    t3, t4 = best_thr(Y, tr3), best_thr(Y, tr4)
    return (te3 >= t3) | (te4 >= t4) | (colour & (te4 >= FC_THR)), t3, t4, te4


def v16_mark():
    s = scores()
    return rule_marks(s["R"], s["D"], s["J"], s["E4"], s["r"], s["d"], s["j"], s["e4"], s["colour"])


CRACK_BOARD = "模組板出現裂損，並非單純表層刮傷。"                     # the sentence the bright chip-mark crack boxes carry since v04
CRACK_SURFACE = "模組表面出現明顯裂紋，推測為外部物理衝擊所造成。"   # the sentence of the dark close-up crack boxes


def build(mark, crack_add=None, crack_del=None):
    """mark: IR test boxes (rows of outputs/v7/domain_scores.json) to relabel as hotspot.
    crack_add: {(image key, object index in v11): sentence} EO panel boxes to relabel as crack.
    crack_del: [(image key, object index in v11)] crack boxes to relabel as solar_panel. EO indices = idx of outputs/crops/EO/index.csv."""
    s = scores()
    sub = {k: [dict(o) for o in v] for k, v in s["v11"].items()}
    for (k, i), sentence in (crack_add or {}).items():
        o = sub[k][i]
        assert "/EO/" in k and o["label"] == "solar_panel", (k, i, o["label"])
        o["label"], o["reason"] = "crack", sentence
    for k, i in (crack_del or []):
        o = sub[k][i]
        assert o["label"] == "crack", (k, i, o["label"])
        o["label"] = "solar_panel"
        o.pop("reason", None)
    for i, d in enumerate(s["dom"]):
        if s["is_panel"][i] and mark[i]:
            o = sub[d["key"]][d["idx"]]
            o["label"] = "hotspot"
            o["reason"] = BYPASS if d["strip_z"] >= STRIP_THR else SPOT
    for k, objs in sub.items():
        c, _ = cleanup([to_poly(o["points"]) for o in objs], [o["label"] for o in objs])
        drop = {i for i, v in c.items() if v in RULES}
        assert all(objs[i]["label"] == "solar_panel" for i in drop)
        sub[k] = [o for i, o in enumerate(objs) if i not in drop]
    return sub


def text(sub):
    return json.dumps(sub, ensure_ascii=False)


def reproduces_v16():
    return text(build(v16_mark()[0])) == open(sorted(glob.glob(os.path.join(ROOT, "submissions/*_v16_*.json")))[0], encoding="utf-8").read()


def write(sub, name, out_dir):
    """-> path in submissions/ (not overwritten if it exists)"""
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "submission.json")
    open(p, "w", encoding="utf-8").write(text(sub))
    dst = os.path.join(ROOT, "submissions", name)
    if os.path.exists(dst):
        print(name, "exists: not overwritten")
    else:
        shutil.copy(p, dst)
    return dst


def counts(sub):
    n = {}
    for v in sub.values():
        for o in v:
            n[o["label"]] = n.get(o["label"], 0) + 1
    return n
