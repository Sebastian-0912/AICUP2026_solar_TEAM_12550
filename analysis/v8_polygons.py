"""Replace the rectangles of a finished submission by polygons that follow the visible module outline
(analysis/poly_refine.py, 'hull'). Labels and reasons are untouched.
Usage: python analysis/v8_polygons.py --src outputs/v6/submission.json --out outputs/v8/submission.json
"""
import argparse, json, os, sys
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poly_refine import ROOT, refine

ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
sub = json.load(open(os.path.join(ROOT, a.src), encoding="utf-8"))
n = ch = 0; npts = []
for key, objs in sub.items():
    gray = cv2.imread(os.path.join(ROOT, "data", key)).max(2)        # visible = any channel above the black level
    for o in objs:
        p = o["points"]
        xs, ys = [q[0] for q in p], [q[1] for q in p]
        box = (min(xs), min(ys), max(xs), max(ys))
        new = [[round(x, 1), round(y, 1)] for x, y in refine(gray, box, "hull")]
        n += 1; ch += len(new) != 4 or new[0] != [round(box[0], 1), round(box[1], 1)]
        o["points"] = new; npts.append(len(new))
os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
json.dump(sub, open(os.path.join(ROOT, a.out), "w", encoding="utf-8"), ensure_ascii=False)
print(f"{a.out}: {ch} of {n} objects changed ({ch / n:.0%}); vertices per polygon max {max(npts)}, mean {sum(npts) / len(npts):.1f}")
