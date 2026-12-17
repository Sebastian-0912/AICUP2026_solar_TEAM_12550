"""v06: v04 + IR hotspot relabelling by the max(ResNet hs_cls, DINOv3 probe) ensemble (LOSO-chosen rule:
drop v4 hotspot if max < 0.3, add v4 panel if max >= 0.9; LOSO mean hotspot F1 0.631 on unseen sites).
Colour IR: drops as the rule, adds only if ResNet >= 0.9 (DINO-only adds on colour = clutter, visual check).
--gray-only: change gray IR only (v06b). EO unchanged (v04).
Usage: python analysis/v6_ensemble_relabel.py [--gray-only] --out outputs/v6
"""
import argparse, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--gray-only", action="store_true"); ap.add_argument("--out", default="outputs/v6")
a = ap.parse_args()
det = json.load(open(os.path.join(ROOT, "outputs/v4/detections.json")))
r = json.load(open(os.path.join(ROOT, "outputs/hs_cls/test_scores.json"))); d = json.load(open(os.path.join(ROOT, "outputs/dino/IR_test_scores.json")))
st = {"drop_gray": 0, "add_gray": 0, "drop_colour": 0, "add_colour": 0}
for x, y in zip(r, d):
    assert x["key"] == y["key"] and x["idx"] == y["idx"]
    if a.gray_only and x["colour"]: continue
    o = det[x["key"]]["objects"][x["idx"]]; p = max(x["score"], y["score"]); c = "colour" if x["colour"] else "gray"
    if o["label"] == "hotspot" and p < 0.3:
        o["label"] = "solar_panel"; st["drop_" + c] += 1
    elif o["label"] == "solar_panel" and p >= 0.9 and (c == "gray" or x["score"] >= 0.9):
        o["label"] = "hotspot"; st["add_" + c] += 1
os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
json.dump(det, open(os.path.join(ROOT, a.out, "detections.json"), "w"), ensure_ascii=False)
n = lambda l: sum(o["label"] == l for v in det.values() for o in v["objects"])
print(a.out, st, f"-> hotspot {n('hotspot')}, crack {n('crack')}, panel {n('solar_panel')}")
