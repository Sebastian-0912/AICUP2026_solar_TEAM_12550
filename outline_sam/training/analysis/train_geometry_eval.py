"""Compare official detector rectangles and current polygon/cleanup rules on TRAIN.

Run the official detector first with analysis/detect_train.sh, then:
  python analysis/train_geometry_eval.py

Geometry ignores defect classes. IoU/Dice use greedy one-to-one matching by
descending polygon IoU; unmatched GTs contribute zero. Object F1 uses IoU >=
0.50/0.75/0.90. Competition F1_TIoU is also reported with detector labels retained.
The detector was trained on this data; these are training-fit diagnostics.
"""
import argparse
import ast
import collections
import csv
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import box as sbox
from shapely.ops import unary_union

import failure_analysis as fa
from poly_refine import refine
from tiou import CLASSES, _score_image, to_poly

ROOT = Path(__file__).resolve().parents[1]
KW = {"EO": dict(off=0.5, ring=1, clip=True), "IR": dict(off=0.0, ring=1, clip=True)}
STAGES = ("rectangle", "polygon", "polygon_cleanup")
THRESHOLDS = (0.5, 0.75, 0.9)


def load_cleanup():
    # box_cleanup.py has legacy import-time reads of test submissions absent on
    # fresh checkouts. Execute its unchanged reusable functions without those I/O.
    path = ROOT / "analysis/box_cleanup.py"
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_parts", "cleanup")]
    ns = dict(np=np, collections=collections, sbox=sbox, unary_union=unary_union,
              REMOVE=("group", "fragment", "double", "split"), SPLIT_BY_SIZE=False)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["cleanup"]


def match(g, p):
    ng, npred = len(g), len(p)
    inter = np.zeros((ng, npred), dtype=float)
    if ng and npred:
        inter = shapely.area(shapely.intersection(np.array(g, object)[:, None], np.array(p, object)[None, :]))
    ga, pa = np.array([x.area for x in g]), np.array([x.area for x in p])
    denom = ga[:, None] + pa[None, :] - inter
    ious = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
    gi, pi = np.where(ious > 0)
    order = np.lexsort((pi, gi, -ious[gi, pi]))
    used_g, used_p, pairs = set(), set(), []
    for ix in order:
        a, b = int(gi[ix]), int(pi[ix])
        if a not in used_g and b not in used_p:
            used_g.add(a)
            used_p.add(b)
            overlap = float(ious[a, b])
            pairs.append((a, b, overlap, 2 * overlap / (1 + overlap)))
    return pairs


def fresh():
    return dict(images=0, n_gt=0, n_pred=0, sum_iou=0., sum_dice=0.,
                tp={str(t): 0 for t in THRESHOLDS}, intersection=0., gt_area=0., pred_area=0.,
                tiou={c: dict(r=0., s=0., ng=0, np=0) for c in CLASSES})


def official_scores(g, p):
    """Vectorized intersections, preserving analysis/tiou.py's exact tie rules."""
    r, s = np.zeros(len(g)), np.zeros(len(p))
    if not g or not p:
        return r, s
    areas = shapely.area(shapely.intersection(np.array(g, object)[:, None], np.array(p, object)[None, :]))
    ga, pa = np.array([q.area for q in g]), np.array([q.area for q in p])
    for gi, pi in enumerate(areas.argmax(axis=1)):
        a = areas[gi, pi]
        if a > 0:
            r[gi] = a / (ga[gi] + pa[pi] - a) * a / ga[gi]
    keep = {}
    for pi, gi in enumerate(areas.argmax(axis=0)):
        a = areas[gi, pi]
        if a <= 0:
            continue
        others = [g[j] for j in np.flatnonzero(areas[:, pi] > 0) if j != gi]
        o = p[pi].intersection(unary_union(others)).difference(g[gi]).area / pa[pi] if others else 0.
        s[pi] = a / (ga[gi] + pa[pi] - a) * (1-o)
        if gi not in keep:
            keep[gi] = pi
        elif s[pi] > s[keep[gi]]:
            s[keep[gi]] = 0.
            keep[gi] = pi
        else:
            s[pi] = 0.
    return r, s


def add(stats, g, p, pairs, gt_objs, pred_objs, verify=False):
    stats["images"] += 1
    stats["n_gt"] += len(g)
    stats["n_pred"] += len(p)
    stats["sum_iou"] += sum(v[2] for v in pairs)
    stats["sum_dice"] += sum(v[3] for v in pairs)
    for t in THRESHOLDS:
        stats["tp"][str(t)] += sum(v[2] >= t for v in pairs)
    gu, pu = unary_union(g), unary_union(p)
    stats["intersection"] += gu.intersection(pu).area
    stats["gt_area"] += gu.area
    stats["pred_area"] += pu.area
    for c in CLASSES:
        gc = [x for x, o in zip(g, gt_objs) if o["label"] == c]
        pc = [x for x, o in zip(p, pred_objs) if o["label"] == c]
        r, s = official_scores(gc, pc)
        if verify:
            rr, ss, _ = _score_image(gc, pc)
            assert np.allclose(r, rr, atol=1e-12, rtol=0)
            assert np.allclose(s, ss, atol=1e-12, rtol=0)
        z = stats["tiou"][c]
        z["r"] += sum(r)
        z["s"] += sum(s)
        z["ng"] += len(gc)
        z["np"] += len(pc)


def finish(z):
    ng, npred = z["n_gt"], z["n_pred"]
    out = dict(images=z["images"], n_gt=ng, n_pred=npred,
               mean_iou_all_gt=z["sum_iou"] / ng if ng else 0.,
               mean_dice_all_gt=z["sum_dice"] / ng if ng else 0., object_metrics={})
    for t in THRESHOLDS:
        tp = z["tp"][str(t)]
        out["object_metrics"][str(t)] = dict(tp=tp, fp=npred-tp, fn=ng-tp,
            precision=tp / npred if npred else 0., recall=tp / ng if ng else 0.,
            f1=2*tp / (ng+npred) if ng+npred else 0.)
    a, g, p = z["intersection"], z["gt_area"], z["pred_area"]
    out["foreground_union_iou"] = a / (g+p-a) if g+p-a else 0.
    out["foreground_union_dice"] = 2*a / (g+p) if g+p else 0.
    out["official_by_class"] = {}
    for c, v in z["tiou"].items():
        r, pr = v["r"] / v["ng"] if v["ng"] else 0., v["s"] / v["np"] if v["np"] else 0.
        if v["ng"] or v["np"]:
            out["official_by_class"][c] = dict(recall=r, precision=pr, f1=2*r*pr/(r+pr) if r+pr else 0., n_gt=v["ng"], n_pred=v["np"])
    out["official_F1_TIoU"] = float(np.mean([v["f1"] for v in out["official_by_class"].values()]))
    return out


def tile(img, gt_pts, rect_pts, poly_pts, label, metrics, size=360):
    q = to_poly(gt_pts)
    x0, y0, x1, y1 = q.bounds
    side = max(x1-x0, y1-y0)*1.55
    ox, oy = (x0+x1-side)/2, (y0+y1-side)/2
    f = size/side
    out = cv2.warpAffine(img, np.float32([[f, 0, -ox*f], [0, f, -oy*f]]), (size, size), borderValue=(25,25,25))
    for pts, color, thick in ((gt_pts, (0,0,255), 4), (rect_pts, (255,210,0), 2), (poly_pts, (40,240,40), 2)):
        if pts is None:
            continue
        pp = to_poly(pts)
        if pp.geom_type != "Polygon":
            continue
        pix = ((np.asarray(pp.exterior.coords)-[ox,oy])*f).round().astype(np.int32)
        cv2.polylines(out, [pix], True, color, thick, cv2.LINE_AA)
    bar = np.full((62,size,3), 22, np.uint8)
    for i, line in enumerate((label, f"IoU rect {metrics[0]:.3f} -> cleaned {metrics[1]:.3f}")):
        cv2.putText(bar,line,(6,22+i*26),cv2.FONT_HERSHEY_SIMPLEX,.47,(240,240,240),1,cv2.LINE_AA)
    return np.vstack([out,bar])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--detections", type=Path, default=ROOT/"outputs/analysis/detect")
    ap.add_argument("--out", type=Path, default=ROOT/"outputs/train_geometry")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gt_all = fa.load_gt(str(ROOT/"data/train"))
    gt = {k:v for k,v in gt_all.items() if not k.endswith("#size")}
    for mod in KW:
        label_dir = args.detections / f"train_{mod}/labels"
        assert label_dir.is_dir(), f"Run detector first: missing {label_dir}"
    raw = fa.load_pred_raw(str(args.detections), str(ROOT/"data/train"))
    predictions = fa.apply(raw, {c:.25 for c in CLASSES})
    print(f"Loaded {len(gt)} GT images and {sum(len(v) for v in predictions.values())} predictions", flush=True)
    cleanup = load_cleanup()
    stats = {stage:{scope:fresh() for scope in ("all","EO","IR")} for stage in STAGES}
    gt_rows, img_rows, candidates = [], [], []
    removals = collections.Counter()
    for ix, (key, objs) in enumerate(sorted(gt.items())):
        mod, stem = key.split("/")
        img_path = ROOT/"data/train"/mod/"image"/f"{stem}.jpg"
        img = cv2.imread(str(img_path))
        assert img is not None, img_path
        gray = img.max(2)
        original = predictions[key]
        # Match submission serialization: corrected polygon coordinates rounded to 0.1 px.
        polished = [dict(o, points=[[round(x,1),round(y,1)] for x,y in refine(gray, o["box"], "hull", **KW[mod])]) for o in original]
        polys = [to_poly(o["points"]) for o in polished]
        assert all(p is not None for p in polys)
        changes, _ = cleanup(polys, [o["label"] for o in polished]) if polys else ({}, [])
        drop = {i for i,r in changes.items() if r in ("group","fragment","double")}
        removals.update((mod, changes[i]) for i in drop)
        stages = dict(rectangle=original, polygon=polished, polygon_cleanup=[o for i,o in enumerate(polished) if i not in drop])
        g = [to_poly(o["points"]) for o in objs]
        assert all(p is not None for p in g), key
        per_stage = {}
        for stage, pred_objs in stages.items():
            p = [to_poly(o["points"]) for o in pred_objs]
            pairs = match(g,p)
            per_stage[stage] = {a:(b,iou,dice) for a,b,iou,dice in pairs}
            # Do expensive official scoring once per image, merge its accumulator.
            one = fresh()
            add(one,g,p,pairs,objs,pred_objs,verify=ix < 10 or ix % 100 == 0)
            for scope in (mod,"all"):
                acc=stats[stage][scope]
                for name in ("images","n_gt","n_pred","sum_iou","sum_dice","intersection","gt_area","pred_area"):
                    acc[name] += one[name]
                for t in one["tp"]:
                    acc["tp"][t] += one["tp"][t]
                for c in CLASSES:
                    for name in ("r","s","ng","np"):
                        acc["tiou"][c][name] += one["tiou"][c][name]
            result=finish(one)
            img_rows.append(dict(image=key,stage=stage,n_gt=len(g),n_pred=len(p),mean_iou=result["mean_iou_all_gt"],mean_dice=result["mean_dice_all_gt"],f1_050=result["object_metrics"]["0.5"]["f1"]))
        for gi,obj in enumerate(objs):
            row=dict(image=key,gt_index=gi,label=obj["label"])
            for stage in STAGES:
                pi,iou,dice=per_stage[stage].get(gi,(-1,0.,0.))
                row.update({f"{stage}_pred_index":pi, f"{stage}_iou":iou, f"{stage}_dice":dice})
            gt_rows.append(row)
            a=per_stage["rectangle"].get(gi,(-1,0.,0.))
            b=per_stage["polygon_cleanup"].get(gi,(-1,0.,0.))
            candidates.append((b[1]-a[1],b[1],key,gi,obj["points"],original[a[0]]["points"] if a[0]>=0 else None,
                               stages["polygon_cleanup"][b[0]]["points"] if b[0]>=0 else None,a[1],b[1]))
        if (ix+1)%100==0:
            print(f"Evaluated {ix+1}/{len(gt)} images",flush=True)
    results={stage:{scope:finish(v) for scope,v in scopes.items()} for stage,scopes in stats.items()}
    metadata=dict(scope="ALL TRAIN IMAGES; detector trained on these images; not held-out validation",
        settings=dict(image_size=1280,inference_conf=.05,final_conf=.25,nms_iou=.45,polygon=KW,polygon_rounding_px=.1,
                      cleanup_rules=["group","fragment","double"],labels="original detector labels, not downstream defect classifiers"),
        definitions=dict(mean_iou_all_gt="Greedy one-to-one matching by descending polygon IoU, ignore class; unmatched GT = 0; mean over ALL GT instances",
            mean_dice_all_gt="Mean of per-instance 2*intersection/(GT area + prediction area), same matching; unmatched GT = 0",
            object_f1="2*TP/(number GT + number predictions), one-to-one matches with polygon IoU >= threshold; ignore class",
            foreground_union="Areas of union of all module polygons per image; areas pooled over dataset. Foreground Dice equals foreground pixel F1; boundaries between adjacent modules are not evaluated",
            official_F1_TIoU="Repository implementation analysis/tiou.py; detector's original 3 class labels retained"),
        official_scorer_verification="Vectorized scoring compared to unchanged analysis/tiou.py on first 10 and every 100th image, all three geometry stages and all classes; absolute tolerance 1e-12",
        weights_sha256=hashlib.sha256((ROOT/"baseline/prb/runs/train/pv/weights/best.pt").read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"analysis/poly_refine.py",ROOT/"analysis/box_cleanup.py",ROOT/"analysis/tiou.py")},
        removed={f"{m}/{r}":n for (m,r),n in sorted(removals.items())})
    for name, rows in (("per_gt.csv",gt_rows),("per_image.csv",img_rows)):
        with (args.out/name).open("w",newline="") as fh:
            w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary=dict(metadata=metadata,results=results)
    (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    # Include gains, typical cases and remaining failures with IDs to inspect.
    gain=sorted(candidates,key=lambda x:-x[0])
    worst=sorted(candidates,key=lambda x:x[1])
    typical=sorted(candidates,key=lambda x:abs(x[1]-.95))
    selected=[]; seen=set()
    for subset in (gain,typical,worst):
        count=0
        for r in subset:
            if r[2] in seen: continue
            selected.append(r); seen.add(r[2]); count+=1
            if count==4: break
    tiles=[]
    for delta,iou,key,gi,gpts,rpts,ppts,ri,pi in selected:
        mod,stem=key.split("/")
        im=cv2.imread(str(ROOT/"data/train"/mod/"image"/f"{stem}.jpg"))
        tiles.append(tile(im,gpts,rpts,ppts,f"{key} GT #{gi}",(ri,pi)))
    sheet=np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
    cv2.imwrite(str(args.out/"examples.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,94])
    lines=["<!doctype html><meta charset='utf-8'><title>Train geometry evaluation</title>",
           "<style>body{font:16px sans-serif;margin:28px;max-width:1500px;background:#181b20;color:#eee}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #555}img{max-width:100%}a{color:#8cf}</style>",
           "<h1>Train 框與輪廓評估</h1><p>官方偵測器已看過這些訓練圖；以下是 train fit，不是獨立驗證。幾何指標忽略 crack / hotspot / solar_panel 分類。</p>",
           "<p>IoU、Dice：依 IoU 由高到低一對一配對，未配對 GT 計 0，再對所有 GT 平均。F1：物件偵測 F1，IoU ≥ 0.5 才算 TP。競賽 F1_TIoU 另外保留原偵測器類別。</p>",
           "<table><tr><th>Scope</th><th>Stage</th><th>GT / pred</th><th>Mean IoU</th><th>Mean Dice</th><th>F1 @ 0.50</th><th>F1 @ 0.75</th><th>F1 @ 0.90</th><th>Official F1_TIoU</th></tr>"]
    for scope in ("all","EO","IR"):
        for stage in STAGES:
            z=results[stage][scope]
            vals=[scope,stage,f"{z['n_gt']:,} / {z['n_pred']:,}",f"{z['mean_iou_all_gt']:.5f}",f"{z['mean_dice_all_gt']:.5f}"]
            vals += [f"{z['object_metrics'][str(t)]['f1']:.5f}" for t in THRESHOLDS]
            vals += [f"{z['official_F1_TIoU']:.5f}"]
            lines.append("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in vals)+"</tr>")
    lines += ["</table><h2>Examples: gains / typical cases / worst remaining cases</h2><p>White = GT; cyan = baseline rectangle; green = corrected and cleaned outline. No green outline means that GT is unmatched.</p>",
              "<a href='examples.jpg'><img src='examples.jpg'></a>","<p><a href='summary.json'>All metrics and settings (JSON)</a> · <a href='per_gt.csv'>Per GT CSV</a> · <a href='per_image.csv'>Per image CSV</a></p>"]
    (args.out/"report.html").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(results,indent=2),flush=True)
    print(f"Wrote {args.out/'report.html'}",flush=True)


if __name__ == "__main__":
    main()
