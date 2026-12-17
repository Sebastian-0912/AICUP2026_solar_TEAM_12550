"""P0 validation protocol: ResNet-18 hotspot classifier (analysis/hs_cls.py, unchanged settings) trained once per held-out
site for ALL 12 sites (the earlier runs only held out G01-G04). Nothing in outputs/hs_cls is touched: everything goes to
outputs/p0/resnet/ (model hs_<site>.pt, det_scores_<site>.json = held-out detector boxes, gt_scores_<site>.json = held-out label boxes).
Usage (repo root, env AICUP): PYTHONHASHSEED=0 python analysis/p0_resnet_folds.py
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import failure_analysis as fa
import hs_cls

hs_cls.OUT = os.path.join(fa.ROOT, "outputs/p0/resnet")          # train_fold() writes into hs_cls.OUT
os.makedirs(hs_cls.OUT, exist_ok=True)
args = argparse.Namespace(epochs=10, steps=150, bs=128)          # the defaults used for v05 / v06
gt_c, gt_n, gt_m = hs_cls.load("gt")
det_c, det_n, det_m = hs_cls.load("det")
gt_dict = {k: v for k, v in fa.load_gt(os.path.join(fa.ROOT, "data/train")).items() if k.startswith("IR/") and not k.endswith("#size")}
for site in sorted({m["group"] for m in gt_m}):
    out = os.path.join(hs_cls.OUT, f"gt_scores_{site}.json")
    if os.path.exists(out):
        continue
    model, _ = hs_cls.train_fold(site, args, gt_c, gt_n, gt_m, det_c, det_n, det_m, gt_dict)
    va = [i for i, m in enumerate(gt_m) if m["group"] == site]
    p = hs_cls.predict(model, gt_c[va], gt_n[va])
    json.dump([{"i": i, "score": float(s)} for i, s in zip(va, p)], open(out, "w"))
    print(f"saved {out}", flush=True)
