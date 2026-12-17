"""Frozen DINOv3 ViT-L/16 features for every module crop (+ shift-augmented copies of train crops).

Sets (outputs/dino/<name>.npz with feat float16 [N, 2048] = CLS ‖ mean patch token, and meta json):
  IR_gt, IR_gt_iron     train IR GT crops; second copy through a random ironbow round-trip + gamma/gain LUT
  IR_det                train IR detector-box crops (for official TIoU on held-out groups)
  IR_test               test IR crops (v04 boxes)
  EO_train, EO_train_small   train EO GT crops; second copy down-scaled to 40-130 px and back (test scale)
  EO_test               test EO crops (v1 boxes)
Usage (repo root, env AICUP): python analysis/dino_feats.py
"""
import csv
import json
import os
import random
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hs_cls import make_lut  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/dino")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Extractor:
    def __init__(self):
        self.m = torch.hub.load(os.path.join(ROOT, "third_party/dinov3"), "dinov3_vitl16", source="local",
                                weights=os.path.join(ROOT, "dino_weight/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")).eval().cuda()

    @torch.no_grad()
    def __call__(self, get, n, bs=256):
        out = []
        for s in range(0, n, bs):
            x = np.stack([cv2.resize(get(i), (224, 224), interpolation=cv2.INTER_LINEAR) for i in range(s, min(n, s + bs))])
            x = (x.astype(np.float32) / 255 - MEAN) / STD
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = self.m.forward_features(torch.from_numpy(x.transpose(0, 3, 1, 2)).cuda())
            out.append(torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1).float().cpu().numpy().astype(np.float16))
            if (s // bs) % 20 == 0:
                print(f"   {s}/{n}", flush=True)
        return np.concatenate(out)


def save(name, feat, meta):
    np.savez(os.path.join(OUT, name + ".npz"), feat=feat, meta=json.dumps(meta, ensure_ascii=False))
    print(f"{name}: {feat.shape}", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    ex = Extractor()
    rng = random.Random(0)
    # ---- IR ----
    for name in ("gt", "det", "test"):
        z = np.load(os.path.join(ROOT, "outputs/crops/IR", name + ".npz"))
        crops, meta = z["crop"], json.loads(str(z["meta"]))
        rgb = lambda a: cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
        save(f"IR_{name}", ex(lambda i: rgb(crops[i]), len(crops)), meta)
        if name == "gt":
            luts = []
            for _ in range(len(crops)):
                lut = make_lut(rng, strength=1.5)
                luts.append(np.clip(lut, 0, 255).astype(np.uint8))

            def iron(i):
                c = crops[i]
                o = luts[i][c]
                o[c <= 8] = 0
                return rgb(o)
            save("IR_gt_iron", ex(iron, len(crops)), meta)
    # ---- EO ----
    rows = list(csv.DictReader(open(os.path.join(ROOT, "outputs/crops/EO/index.csv"))))
    load = lambda r: cv2.cvtColor(cv2.imread(os.path.join(ROOT, "outputs/crops/EO", r["path"])), cv2.COLOR_BGR2RGB)
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    save("EO_train", ex(lambda i: load(tr[i]), len(tr)), tr)
    px = [rng.randint(40, 130) for _ in tr]

    def small(i):
        a = load(tr[i])
        return cv2.resize(cv2.resize(a, (px[i], px[i]), interpolation=cv2.INTER_AREA), (160, 160))
    save("EO_train_small", ex(small, len(tr)), tr)
    save("EO_test", ex(lambda i: load(te[i]), len(te)), te)


if __name__ == "__main__":
    main()
