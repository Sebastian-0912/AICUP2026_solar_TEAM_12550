"""Score the test boxes with the SAVED weights of our three trained models (no training).

The training scripts train and then score in one go. This script only loads the weights, so a teammate who received the
weight archive can produce the same score files:
  hotspot ResNet   outputs/hs_cls/hs_all.pt                                   -> outputs/hs_cls/test_scores.json
  crack ResNet     outputs/crack_cls/resnet18_foldall.pt                      -> outputs/crack_cls/test_scores.csv
  network E4       outputs/domain_representation/runs/E4/all_s{0,1,2}.pt      -> .../runs/E4/all_s{0,1,2}_test.npz
Needs the crops of the test boxes first:
  python analysis/hs_crops.py       (IR crops, outputs/crops/IR/test.npz)
  python analysis/crack_crops.py    (EO crops, outputs/crops/EO/)
An existing score file is never replaced: the new scores are compared with it and the largest difference is printed
(use --overwrite to replace it).
Usage (repo root, env AICUP, GPU): python analysis/predict_weights.py [--only hs crack e4] [--overwrite]
"""
import argparse, csv, json, os, sys
import numpy as np
import torch
import torchvision
from torch import nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def weights(path):
    assert os.path.exists(path), f"missing weight file: {os.path.relpath(path, ROOT)} (unpack the weight archive in the repo root)"
    return torch.load(path, map_location="cuda")


def report(name, new, old):
    d = np.abs(np.asarray(new, np.float64) - np.asarray(old, np.float64))
    print(f"  {name}: a score file exists and was kept. Largest difference to it {d.max():.5f}, mean {d.mean():.6f}, "
          f"decisions at 0.5 that differ: {int(((np.asarray(new) >= .5) != (np.asarray(old) >= .5)).sum())} of {len(d)}")


def hotspot_resnet(overwrite):
    import hs_cls
    model = hs_cls.Net().cuda()
    model.load_state_dict(weights(os.path.join(hs_cls.OUT, "hs_all.pt")))
    c, nb, meta = hs_cls.load("test")
    with torch.no_grad():
        p = hs_cls.predict(model, c, nb)
    dst = os.path.join(hs_cls.OUT, "test_scores.json")
    print(f"hotspot ResNet: {len(p)} IR test boxes, score >= 0.5: {int((p >= .5).sum())}")
    if os.path.exists(dst) and not overwrite:
        return report("hotspot ResNet", p, [r["score"] for r in json.load(open(dst))])
    json.dump([{**m, "score": float(s)} for m, s in zip(meta, p)], open(dst, "w"), ensure_ascii=False)
    print("  wrote", os.path.relpath(dst, ROOT))


def crack_resnet(overwrite):
    import crack_cls
    model = torchvision.models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(weights(os.path.join(crack_cls.OUT, "resnet18_foldall.pt")))
    rows = [r for r in csv.DictReader(open(os.path.join(crack_cls.CROPS, "index.csv"))) if r["split"] == "test"]
    p = crack_cls.predict(model.cuda(), rows)
    dst = os.path.join(crack_cls.OUT, "test_scores.csv")
    print(f"crack ResNet: {len(p)} EO test boxes, score > 0.5: {int((p > .5).sum())}")
    if os.path.exists(dst) and not overwrite:
        return report("crack ResNet", p, [float(r["score"]) for r in csv.DictReader(open(dst))])
    with open(dst, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["path", "stem", "idx", "v1_label", "score"])
        for r, s in zip(rows, p):
            wr.writerow([r["path"], r["stem"], r["idx"], r["label"], f"{s:.5f}"])
    print("  wrote", os.path.relpath(dst, ROOT))


def network_e4(overwrite, exp="E4", seeds=(0, 1, 2)):
    import dr_train
    cfg = dict(dr_train.BASE, **dr_train.EXPS[exp])
    assert not cfg["fuse"], "a network that reads the hand-made numbers needs their scaling from the training run"
    z = np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))
    D = dict(crop=z["crop"], nb=z["nb"], y=np.zeros(len(z["crop"]), bool))
    side = np.zeros((len(D["y"]), len(dr_train.PHYS)), np.float32)        # not read by a network without the hand-made numbers
    cin = {"raw": 2, "legacy": 3, "domain": 5}[cfg["input"]]
    out = os.path.join(dr_train.OUT, "runs", exp)
    for k in seeds:
        model = dr_train.Net(cin, cfg["input"] == "legacy" or cfg["fuse"]).cuda()
        model.load_state_dict(weights(os.path.join(out, f"all_s{k}.pt")))
        p, _ = dr_train.predict(model, D, np.arange(len(D["y"])), cfg, side)
        dst = os.path.join(out, f"all_s{k}_test.npz")
        print(f"network {exp} seed {k}: {len(p)} IR test boxes, score >= 0.5: {int((p >= .5).sum())}")
        if os.path.exists(dst) and not overwrite:
            report(f"network {exp} seed {k}", p, np.load(dst)["score"])
            continue
        np.savez_compressed(dst, score=p.astype(np.float32))
        print("  wrote", os.path.relpath(dst, ROOT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["hs", "crack", "e4"], choices=["hs", "crack", "e4"])
    ap.add_argument("--overwrite", action="store_true", help="replace existing score files")
    a = ap.parse_args()
    for name, fn in (("hs", hotspot_resnet), ("crack", crack_resnet), ("e4", network_e4)):
        if name in a.only:
            fn(a.overwrite)
