"""Plan 21, step 1: the row list of our method with a new geometry (the teammate's outlines where they fit better).

A ROW is one object of our detector's list, the unit every stored score is indexed by: thermal rows = rows of
outputs/crops/IR/test.npz (27,885), EO rows = test rows of outputs/crops/EO/index.csv (37,302); both are positions in the v11 file.
The rows stay; each row gets an outline and the upright box (bounding box of the outline) that its features are cut from.
  --mode old   every row keeps its v11 outline and the detector box its stored features were cut from (the check chain)
  --mode new   per image (the 934 images chosen by analysis/tm_outlines.py: error area lower by more than 0.5 points):
               our v11 objects are paired with the teammate's outlines, one to one by overlap (IoU >= 0.3);
               paired row      -> his outline, box = its bounding box; a row that is a crack in v50 keeps our outline and box;
                                  a row whose paired outline is larger than 1.5 x our box AND 1.5 x his median outline keeps ours
                                  too (he drew one outline over two or three modules; his outline is then not used at all,
                                  so our other boxes under it are not duplicates)
               unpaired row    -> ours; flagged 'dup' if at least half of it lies inside his outlines (duplicate or piece)
               his unpaired outline -> a new row at the end of the image's list, if its area is at least 0.3 x his median outline
                                   and less than half of it is covered by the outlines chosen so far
Nothing is removed here: removal happens when the file is built (analysis/nb_build.py), after the labels are known.
Outputs in <out>: base.json (v11 object order + appended objects, labels of v11), rows_ir.json, rows_eo.json, geometry.md
Usage (repo root, env AICUP): python analysis/nb_boxes.py --mode new --out outputs/nb2 [--tm FILE --sel outputs/<version>/per_image.json]
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np
from shapely.ops import unary_union
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiou import to_poly
from tm_outlines import COVER, MIN_ADD, ROOT, TM2, pair

BIG_PAIR = 1.5

_G = {}


def crack_rows():
    """(key, v11 index) of the objects that are cracks in v50: v11 cracks + multi-view additions - far-view removals (analysis/rc_mae.py::v45_state)"""
    import ck_register as R
    import sub_build as sb
    from ck_resnet import OUT as CK
    rows, stems, img, paths, box, rof = R.setup("test")
    crack = np.load(os.path.join(CK, "tracks.npz"))["crack"]
    cand = np.load(os.path.join(CK, "candidates_2frames.npz"), allow_pickle=True)["add"]
    add = {(k, int(i)): sb.CRACK_BOARD for k, i in cand}
    far = [(f"test/EO/image/{rows[i]['stem']}.jpg", int(rows[i]["idx"])) for i in np.nonzero(crack)[0] if len(rof[img[i]]) > 40]
    return add, far


def _image(k):
    ours, his, keep = _G["v11"][k], _G["tm"][k], _G["keep"]
    A, B = [to_poly(o["points"]) for o in ours], [to_poly(o["points"]) for o in his]
    P = {i: j for i, j, _ in pair(A, B)}
    used = set(P.values())
    med = float(np.median([b.area for b in B])) if B else 0.0
    big = {i for i, j in P.items() if B[j].area > BIG_PAIR * A[i].area and B[j].area > BIG_PAIR * med}       # his outline covers more than our module
    refused = {P[i] for i in big}                                  # ... such an outline of his is not used: it must not make our boxes under it 'duplicates'
    UB = unary_union([b for j, b in enumerate(B) if j not in refused]) if len(B) > len(refused) else None
    geo, chosen = [], []
    for i, o in enumerate(ours):
        if i in P and i not in big and (k, i) not in keep:
            b = B[P[i]]
            geo.append(dict(points=[[float(x), float(y)] for x, y in his[P[i]]["points"]], box=[float(v) for v in b.bounds], src="tm", dup=False))
            chosen.append(b)
        else:
            dup = bool(i not in P and UB is not None and A[i] is not None and A[i].intersection(UB).area >= COVER * A[i].area)
            geo.append(dict(points=o["points"], box=None, src="ours", dup=dup))
            if not dup and A[i] is not None:
                chosen.append(A[i])
    added = []
    for j, b in enumerate(B):
        if j in used or b.area < MIN_ADD * med:
            continue
        U = unary_union(chosen) if chosen else None
        if U is None or b.intersection(U).area < COVER * b.area:
            added.append(dict(points=[[float(x), float(y)] for x, y in his[j]["points"]], box=[float(v) for v in b.bounds], src="added", dup=False))
            chosen.append(b)
    return k, geo, added, len(big)


def main():
    import ck_register as R
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["old", "new"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tm", default=TM2, help="the teammate's outline file (default: his second file; v53 used the first with --sel outputs/v52/per_image.json)")
    ap.add_argument("--sel", default="outputs/v54/per_image.json", help="per_image.json of analysis/tm_outlines.py for the same outline file: which images take his outlines")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    v11 = json.load(open(sorted(glob.glob(os.path.join(ROOT, "submissions/*_v11_*.json")))[0], encoding="utf-8"))
    meta = json.loads(str(np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))["meta"]))
    eo = R.rows_of("test")
    ir_rows = [dict(key=m["key"], idx=m["idx"], colour=bool(m["colour"]), box=[float(v) for v in m["box"]], src="ours", dup=False) for m in meta]
    eo_rows = [dict(key=f"test/EO/image/{r['stem']}.jpg", idx=int(r["idx"]), box=[float(r[c]) for c in ("x0", "y0", "x1", "y1")], src="ours", dup=False) for r in eo]
    assert len({(r["key"], r["idx"]) for r in ir_rows + eo_rows}) == sum(len(v) for v in v11.values()) == len(ir_rows) + len(eo_rows)
    base = {k: [dict(o) for o in v] for k, v in v11.items()}
    L = [f"# Row geometry, mode {a.mode}", ""]
    if a.mode == "new":
        add, far = crack_rows()
        keep = ({(k, i) for k, v in v11.items() for i, o in enumerate(v) if o["label"] == "crack"} | set(add)) - set(far)      # the cracks of v50
        used = json.load(open(os.path.join(ROOT, a.sel)))
        sel = sorted(k for k in v11 if used[k]["used"])
        _G.update(v11=v11, tm=json.load(open(os.path.join(ROOT, a.tm), encoding="utf-8")), keep=keep)
        with Pool(20) as p:
            res = p.map(_image, sel, chunksize=8)
        pos = {(r["key"], r["idx"]): r for r in ir_rows + eo_rows}
        colour = {r["key"]: r["colour"] for r in ir_rows}
        n = dict(tm=0, dup=0, added=0, kept=0)
        nbig = sum(r[3] for r in res)
        for k, geo, added, _ in res:
            for i, g in enumerate(geo):
                r = pos[(k, i)]
                r["src"], r["dup"] = g["src"], g["dup"]
                if g["src"] == "tm":
                    r["box"] = g["box"]
                    base[k][i]["points"] = g["points"]
                    n["tm"] += 1
                else:
                    n["dup" if g["dup"] else "kept"] += 1
            for g in added:
                r = dict(key=k, idx=len(base[k]), box=g["box"], src="added", dup=False)
                if "/IR/" in k:
                    ir_rows.append(dict(r, colour=colour.get(k, False)))
                else:
                    eo_rows.append(r)
                base[k].append({"label": "solar_panel", "points": g["points"]})
                n["added"] += 1
        cnt = lambda rows, f: sum(1 for r in rows if f(r))
        L += [f"Images that take the teammate's outlines: {len(sel)} of {len(v11)} (EO {sum('/EO/' in k for k in sel)}, thermal {sum('/IR/' in k for k in sel)}).", "",
              "| rows | all | his outline | ours, kept | ours, flagged duplicate | new rows (only he has the module) |", "|---|---|---|---|---|---|"]
        for name, rows in (("thermal", ir_rows), ("EO", eo_rows)):
            L.append(f"| {name} | {len(rows):,} | {cnt(rows, lambda r: r['src'] == 'tm'):,} | {cnt(rows, lambda r: r['src'] == 'ours' and not r['dup']):,} | {cnt(rows, lambda r: r['dup'])} | {cnt(rows, lambda r: r['src'] == 'added')} |")
        L += ["", f"Pairs not used because his outline covers more than one module (larger than {BIG_PAIR} x our box and {BIG_PAIR} x his median outline): {nbig}."]
    json.dump(base, open(os.path.join(out, "base.json"), "w"), ensure_ascii=False)
    json.dump(ir_rows, open(os.path.join(out, "rows_ir.json"), "w"))
    json.dump(eo_rows, open(os.path.join(out, "rows_eo.json"), "w"))
    L += ["", f"Rows: thermal {len(ir_rows):,}, EO {len(eo_rows):,}; objects in the base file {sum(len(v) for v in base.values()):,}."]
    open(os.path.join(out, "geometry.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
