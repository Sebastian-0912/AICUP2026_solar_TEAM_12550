"""Module lists of the embedding store: outputs/emb/<SET>/meta.json  (read with analysis/emb_io.meta).

One list per set (IR_gt, IR_det, IR_test, EO_gt, EO_test), one entry per module box, in the order of the crop files.
Later steps (test_consistency.py, tta_eval.py, xm_assoc.py) read the list of IR_test (image key, box, index, false-colour flag).
The original script also stored DINOv3 and PRB-FPN features of every box in the same folders; no step of the final flow reads
those features, so that part is not included here.
Needs the crop datasets (analysis/hs_crops.py, analysis/crack_crops.py) and outputs/v6/detections.json.
Usage (repo root, env AICUP): python analysis/emb_store.py
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emb_io import EMB, ROOT  # noqa: E402


def bright(a):
    g = a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    v = g[g > 8]
    return float(v.mean()) if len(v) else 0.0


def load_sets():
    v6 = json.load(open(os.path.join(ROOT, "outputs/v6/detections.json")))
    sets = {}
    for name in ("gt", "det", "test"):
        z = np.load(os.path.join(ROOT, "outputs/crops/IR", name + ".npz"))
        crops, meta = z["crop"], json.loads(str(z["meta"]))
        for i, m in enumerate(meta):
            b = m["box"]
            m["size_px"] = float(np.sqrt(max(b[2] - b[0], 1) * max(b[3] - b[1], 1)))
            m["bright"] = bright(crops[i])
            if name == "test":
                m["label_v06"] = v6[m["key"]]["objects"][m["idx"]]["label"]
                m["group"] = "test_colour" if m["colour"] else "test_gray"
        sets["IR_" + name] = meta
    rows = list(csv.DictReader(open(os.path.join(ROOT, "outputs/crops/EO/index.csv"))))
    for split, name in (("train", "EO_gt"), ("test", "EO_test")):
        meta = []
        for r in rows:
            if r["split"] != split:
                continue
            m = dict(stem=r["stem"], idx=int(r["idx"]), label=r["label"].replace("v1_", ""), group=r["group"], pattern="",
                     box=[float(r[k]) for k in ("x0", "y0", "x1", "y1")], size_px=float(r["scale_px"]), path=r["path"])
            if split == "test":
                m["key"] = f"test/EO/image/{r['stem']}.jpg"
                m["label_v06"] = v6[m["key"]]["objects"][m["idx"]]["label"]
            m["bright"] = bright(cv2.cvtColor(cv2.imread(os.path.join(ROOT, "outputs/crops/EO", r["path"])), cv2.COLOR_BGR2RGB))
            meta.append(m)
        sets[name] = meta
    return sets


def main():
    for name, meta in load_sets().items():
        d = os.path.join(EMB, name)
        os.makedirs(d, exist_ok=True)
        json.dump(meta, open(os.path.join(d, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{name}: {len(meta)} boxes listed", flush=True)


if __name__ == "__main__":
    main()
