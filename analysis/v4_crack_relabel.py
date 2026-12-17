"""v04: v03 detections (IR hotspot filter) + EO crack decisions from the crop classifier (analysis/crack_cls.py).
EO box order in outputs/v3/detections.json is identical to baseline/outputs/detections.json (v3 only changed IR),
so crop idx from outputs/crops/EO/index.csv maps 1:1 to objects.
Rules: v1 crack with score < --drop -> solar_panel ; v1 panel with score >= --add -> crack.
Usage: python analysis/v4_crack_relabel.py [--drop 0.5 --add 0.75]
"""
import argparse, csv, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--drop", type=float, default=0.5); ap.add_argument("--add", type=float, default=0.75)
a = ap.parse_args()
det = json.load(open(os.path.join(ROOT, "outputs/v3/detections.json")))
sc = {(r["stem"], int(r["idx"])): float(r["score"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/crack_cls/test_scores.csv")))}
drop = add = 0
for k, v in det.items():
    if "/EO/" not in k: continue
    stem = os.path.basename(k)[:-4]
    for i, o in enumerate(v["objects"]):
        s = sc.get((stem, i))
        if s is None: continue
        if o["label"] == "crack" and s < a.drop: o["label"] = "solar_panel"; drop += 1
        elif o["label"] == "solar_panel" and s >= a.add: o["label"] = "crack"; add += 1
os.makedirs(os.path.join(ROOT, "outputs/v4"), exist_ok=True)
json.dump(det, open(os.path.join(ROOT, "outputs/v4/detections.json"), "w"), ensure_ascii=False)
n = lambda l: sum(o["label"] == l for v in det.values() for o in v["objects"])
print(f"cracks dropped {drop}, added {add}; totals: crack {n('crack')}, hotspot {n('hotspot')}, panel {n('solar_panel')}")
