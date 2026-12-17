"""Reusable embedding store: outputs/emb/<SET>/  (built by analysis/emb_store.py, never recompute by hand).

Sets (row i of every array = meta[i]):
  IR_gt    train IR labelled modules (GT boxes)        IR_det   train IR detector boxes (bundled best.pt)
  IR_test  test IR boxes of the current submission     EO_gt    train EO labelled modules
  EO_test  test EO boxes of the current submission
Files per set:
  meta.json          list of dicts: stem/key, idx, label (train: GT label; test: v1/v4 label), label_v06 (test),
                     group, pattern (IR hotspots A/B/C/D), colour (IR test), box [x0,y0,x1,y1], size_px, bright
  dino_pooled.npz    DINOv3 ViT-L/16: cls, pmean, pmax  (N, 1024) float16
  dino_patch64.npy   DINOv3 patch tokens, 14x14 grid, PCA-64 (N, 196, 64) float16  (PCA in outputs/emb/pca_<MOD>.npz)
  yolo.npz           official detector: backbone (layer 10), neck (layer 59), global-avg-pooled (N, 1024) float16
  dense.npz          (added by analysis/emb_analysis.py) patch anomaly maps nn / pos (N, 196) + module scores

Usage:
  from emb_io import meta, dino, yolo, patches, dense, image_key
  m = meta("IR_test"); f = dino("IR_test")["cls"]
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB = os.path.join(ROOT, "outputs/emb")
SETS = ["IR_gt", "IR_det", "IR_test", "EO_gt", "EO_test"]


def meta(name):
    return json.load(open(os.path.join(EMB, name, "meta.json"), encoding="utf-8"))


def _npz(name, fn):
    z = np.load(os.path.join(EMB, name, fn))
    return {k: z[k].astype(np.float32) for k in z.files}


def dino(name):
    return _npz(name, "dino_pooled.npz")


def yolo(name):
    return _npz(name, "yolo.npz")


def dense(name):
    return _npz(name, "dense.npz")


def patches(name):
    """(N, 196, 64) float16 memory-map."""
    return np.load(os.path.join(EMB, name, "dino_patch64.npy"), mmap_mode="r")


def image_key(m):
    return m.get("key") or m["stem"]
