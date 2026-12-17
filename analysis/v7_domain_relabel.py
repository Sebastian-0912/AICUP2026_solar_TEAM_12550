"""v07 = v06 + hotspots proposed by the domain-feature model (gap_z + strip, analysis/hs_domain*.py).
Rule (leave-one-site-out choice): keep every v06 hotspot; a v06 panel becomes a hotspot if the domain score >= --thr.
EO unchanged. Usage: python analysis/v7_domain_relabel.py [--thr 0.99] [--gray-only] [--out outputs/v7]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hs_domain import ROOT, add_z, extract, make_model

ap = argparse.ArgumentParser(); ap.add_argument("--thr", type=float, default=0.99); ap.add_argument("--gray-only", action="store_true")
ap.add_argument("--out", default="outputs/v7"); a = ap.parse_args()
FEATS = ["gap_z", "strip_c_hi_z"]
aug = ["aug g0.7", "aug g1.4", "aug mildS"]
Fg, Mg = extract("gt", ["orig"] + aug); Ft, Mt = extract("test", ["orig"])
names = add_z(Fg["orig"], Mg)[1]; cols = [names.index(n) for n in FEATS]
y = np.array([m["label"] == "hotspot" for m in Mg])
m = make_model("logreg").fit(np.concatenate([add_z(Fg[l], Mg)[0][:, cols] for l in ["orig"] + aug]), np.concatenate([y] * 4))
Xt = add_z(Ft["orig"], Mt)[0]
p = m.predict_proba(Xt[:, cols])[:, 1]
os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
json.dump([{"key": t["key"], "idx": t["idx"], "colour": t["colour"], "score": float(s), "gap_z": float(x[cols[0]]), "strip_z": float(x[cols[1]])}
           for t, s, x in zip(Mt, p, Xt)], open(os.path.join(ROOT, a.out, "domain_scores.json"), "w"))
det = json.load(open(os.path.join(ROOT, "outputs/v6/detections.json")))
st = {"add_gray": 0, "add_colour": 0}
for t, s in zip(Mt, p):
    if a.gray_only and t["colour"]: continue
    o = det[t["key"]]["objects"][t["idx"]]
    if o["label"] == "solar_panel" and s >= a.thr:
        o["label"] = "hotspot"; st["add_colour" if t["colour"] else "add_gray"] += 1
json.dump(det, open(os.path.join(ROOT, a.out, "detections.json"), "w"), ensure_ascii=False)
n = lambda l: sum(o["label"] == l for v in det.values() for o in v["objects"])
col = np.array([t["colour"] for t in Mt]); v6 = np.array([json.load(open(os.path.join(ROOT, "outputs/v6/detections.json")))[t["key"]]["objects"][t["idx"]]["label"] == "hotspot" for t in Mt]) if False else None
print(f"model: logistic on {FEATS}, coef {m[-1].coef_[0].round(2).tolist()}")
print(a.out, st, f"-> hotspot {n('hotspot')}, crack {n('crack')}, panel {n('solar_panel')}")
for thr in (0.9, 0.95, 0.98, 0.99, 0.995):
    print(f"   score >= {thr}: gray {(p[~col] >= thr).sum()}, colour {(p[col] >= thr).sum()}")
