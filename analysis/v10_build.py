"""v10 / v11: corrected polygons, and the domain hotspots with repaired cause sentences.

v10 = v06 labels and sentences (= v08) + corrected polygons (POLY below; v08 used off=0.5, pad=0 for both modalities).
v11 = v10 + the hotspots added by the domain model (the same 66 as v09), where
        - every anomaly that already existed in v06 keeps its v06 sentence (v09 re-generated them and 24 changed),
        - each added hotspot gets its sentence from its measurements:
            strip_z >= STRIP_THR -> bypass-diode sentence (pattern A look: a warm strip)
            otherwise            -> v09's sentence if it is not a bypass-diode one, else the hidden-crack / electrical-fault sentence
Usage (repo root, env AICUP): python analysis/v10_build.py
"""
import json
import os
import re
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poly_refine import ROOT, refine

POLY = {"EO": dict(off=0.5, ring=1, clip=True), "IR": dict(off=0.0, ring=1, clip=True)}
STRIP_THR = 3.0
BYPASS = "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。"
SPOT = "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。"
is_bypass = lambda r: bool(re.search("旁路|電池串|整串", r or ""))

v6 = json.load(open(os.path.join(ROOT, "outputs/v6/submission.json"), encoding="utf-8"))
v9 = json.load(open(os.path.join(ROOT, "submissions/20261126_v09_v06-domain-hotspots-plus-polygons.json"), encoding="utf-8"))
dom = {(d["key"], d["idx"]): d for d in json.load(open(os.path.join(ROOT, "outputs/v7/domain_scores.json")))}

v10, v11 = {}, {}
n = changed = 0
st = {"added": 0, "bypass by strip": 0, "kept v09 sentence": 0, "bypass -> spot sentence": 0}
for key, objs in v6.items():
    mod = key.split("/")[1]
    gray = cv2.imread(os.path.join(ROOT, "data", key)).max(2)
    v10[key], v11[key] = [], []
    for i, o in enumerate(objs):
        p = o["points"]
        xs, ys = [q[0] for q in p], [q[1] for q in p]
        box = (min(xs), min(ys), max(xs), max(ys))
        pts = [[round(x, 1), round(y, 1)] for x, y in refine(gray, box, "hull", **POLY[mod])]
        n += 1
        changed += len(pts) != 4 or pts[0] != [round(box[0], 1), round(box[1], 1)]
        a = dict(o, points=pts)
        v10[key].append(a)
        b = dict(a)
        if o["label"] == "solar_panel" and v9[key][i]["label"] == "hotspot":
            d = dom[(key, i)]
            st["added"] += 1
            if d["strip_z"] >= STRIP_THR:
                r = BYPASS; st["bypass by strip"] += 1
            elif not is_bypass(v9[key][i]["reason"]):
                r = v9[key][i]["reason"]; st["kept v09 sentence"] += 1
            else:
                r = SPOT; st["bypass -> spot sentence"] += 1
            b = {"label": "hotspot", "points": pts, "reason": r}
        v11[key].append(b)
for name, sub in (("v10", v10), ("v11", v11)):
    os.makedirs(os.path.join(ROOT, "outputs", name), exist_ok=True)
    json.dump(sub, open(os.path.join(ROOT, "outputs", name, "submission.json"), "w", encoding="utf-8"), ensure_ascii=False)
    c = {l: sum(o["label"] == l for v in sub.values() for o in v) for l in ("solar_panel", "hotspot", "crack")}
    print(f"outputs/{name}/submission.json: {c}")
print(f"polygons: {changed} of {n} objects are not the plain rectangle ({changed / n:.0%}); settings {POLY}")
print("added hotspots:", st)
