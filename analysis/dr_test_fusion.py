"""Apply the score combinations of dr_fusion.py to the test boxes and count what would change against v11 (no labels on test).

Hand-made variants are refitted on all 12 train sites (no held-out site is needed for test). Thresholds come from the
held-out train scores (best pooled F1 over the 12 held-out sites), never from test.
Output: outputs/domain_representation/test_fusion.{md,json}, test_scores.npz
Usage: python analysis/dr_test_fusion.py
"""
import collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hs_domain as hd
from dr_bench import OUT, ROOT, baselines, load
from dr_fusion import best_thr

D = load()
Y = D["y"]


def hand_variants(F, meta):
    X, names = hd.add_z(F, meta)
    raw = lambda n: F[:, hd.NAMES.index(n)]
    z = lambda n: X[:, names.index(n)]
    col = lambda *a: np.stack(a, 1)
    return {"D": col(z("gap_z"), z("strip_c_hi_z")), "E": col(raw("gap"), raw("strip_c_hi"), z("gap_z"), z("strip_c_hi_z")),
            "J": col(z("gap_z"), z("strip_c_hi_z"), np.log1p(raw("noise")))}


def main():
    Fg, Mg = hd.extract("gt", ["orig"])
    Ft, Mt = hd.extract("test", ["orig"])
    Vg, Vt = hand_variants(Fg["orig"], Mg), hand_variants(Ft["orig"], Mt)
    res = np.array([r["score"] for r in json.load(open(os.path.join(ROOT, "outputs/hs_cls/test_scores.json")))])
    dino = np.array([r["score"] for r in json.load(open(os.path.join(ROOT, "outputs/dino/IR_test_scores.json")))])
    dom = json.load(open(os.path.join(ROOT, "outputs/v7/domain_scores.json")))
    assert all(a["key"] == b["key"] and a["idx"] == b["idx"] for a, b in zip(Mt, dom))
    colour = np.array([m["colour"] for m in Mt])
    key = np.array([m["key"] for m in Mt])
    v11 = json.load(open(sorted(glob.glob(os.path.join(ROOT, "submissions/*v11*.json")))[0], encoding="utf-8"))
    cur = np.array([v11[m["key"]][m["idx"]]["label"] == "hotspot" for m in Mt])
    B = baselines()
    oof_h = np.load(os.path.join(OUT, "oof_hand.npz"))
    oof = {"D": B["hand-made gap+strip (P0)"], "E": [oof_h[k] for k in oof_h.files if k.startswith("E ")][0].astype(np.float64),
           "J": [oof_h[k] for k in oof_h.files if k.startswith("J ")][0].astype(np.float64)}
    hand_t = {"D": np.array([d["score"] for d in dom])}
    for v in ("E", "J"):
        hand_t[v] = hd.make_model("lr").fit(Vg[v], Y).predict_proba(Vt[v])[:, 1]
    lines = ["## Score combinations applied to the test boxes [test, no labels]", "",
             "Threshold = best pooled F1 on the 12 held-out train sites. 'v11' = hotspots in the current best file (418).", "",
             "| combination | threshold | gray: hotspots | gray: also in v11 | gray: new | gray: v11 hotspots dropped | false colour: hotspots | false colour: also in v11 | false colour: new | false colour: v11 hotspots dropped | images with 3+ hotspots |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    out, scores = {}, {}
    for name, tr, te in [("mean(ResNet, DINOv3, hand-made D)", (B["ResNet (P0)"] + B["DINOv3 linear (P0)"] + oof["D"]) / 3, (res + dino + hand_t["D"]) / 3),
                         ("mean(ResNet, DINOv3, hand-made E)", (B["ResNet (P0)"] + B["DINOv3 linear (P0)"] + oof["E"]) / 3, (res + dino + hand_t["E"]) / 3),
                         ("mean(ResNet, DINOv3, hand-made J)", (B["ResNet (P0)"] + B["DINOv3 linear (P0)"] + oof["J"]) / 3, (res + dino + hand_t["J"]) / 3),
                         ("hand-made E alone", oof["E"], hand_t["E"]), ("hand-made J alone", oof["J"], hand_t["J"])]:
        thr = best_thr(Y, tr)
        p = te >= thr
        c = collections.Counter(key[p])
        row = [name, f"{thr:.3f}"]
        for m in (~colour, colour):
            row += [int((p & m).sum()), int((p & cur & m).sum()), int((p & ~cur & m).sum()), int((~p & cur & m).sum())]
        row.append(sum(v >= 3 for v in c.values()))
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
        out[name] = row[1:]
        scores[name] = te
    lines += ["", f"v11 itself: gray {int((cur & ~colour).sum())} hotspots, false colour {int((cur & colour).sum())}.",
              f"Median score on false-colour boxes / gray boxes: ResNet {np.median(res[colour]):.4f} / {np.median(res[~colour]):.4f}, DINOv3 {np.median(dino[colour]):.4f} / {np.median(dino[~colour]):.4f}, "
              f"hand-made D {np.median(hand_t['D'][colour]):.4f} / {np.median(hand_t['D'][~colour]):.4f}.",
              f"99th percentile: ResNet {np.percentile(res[colour], 99):.3f} / {np.percentile(res[~colour], 99):.3f}, DINOv3 {np.percentile(dino[colour], 99):.3f} / {np.percentile(dino[~colour], 99):.3f}, "
              f"hand-made D {np.percentile(hand_t['D'][colour], 99):.3f} / {np.percentile(hand_t['D'][~colour], 99):.3f}, hand-made J {np.percentile(hand_t['J'][colour], 99):.3f} / {np.percentile(hand_t['J'][~colour], 99):.3f}."]
    p = os.path.join(OUT, "oof_runs_all.npz")
    if os.path.exists(p):                                           # trained networks (dr_train.py --fold all --test), seeds averaged
        R = np.load(p)
        lines += ["", "### With a trained network added to mean(ResNet, DINOv3, hand-made J)", "",
                  "| network | test seeds | threshold | gray: hotspots | gray: new | false colour: hotspots | false colour: new | network alone, 99th percentile of the score: gray / false colour |",
                  "|---|---|---|---|---|---|---|---|"]
        for e in R.files:
            fs = sorted(glob.glob(os.path.join(OUT, "runs", e, "all_s*_test.npz")))
            if not fs or np.isnan(R[e]).any():
                continue
            nt = np.mean([np.load(f)["score"] for f in fs], 0)
            tr = (B["ResNet (P0)"] + B["DINOv3 linear (P0)"] + oof["J"] + R[e].astype(np.float64)) / 4
            te = (res + dino + hand_t["J"] + nt) / 4
            thr = best_thr(Y, tr)
            q = te >= thr
            lines.append(f"| {e} | {len(fs)} | {thr:.3f} | {int((q & ~colour).sum())} | {int((q & ~cur & ~colour).sum())} | {int((q & colour).sum())} | {int((q & ~cur & colour).sum())} | "
                         f"{np.percentile(nt[~colour], 99):.3f} / {np.percentile(nt[colour], 99):.3f} |")
            out["with network " + e] = [float(thr), int((q & ~colour).sum()), int((q & ~cur & ~colour).sum()), int((q & colour).sum()), int((q & ~cur & colour).sum())]
            scores["net_" + e] = nt
    print("\n".join(lines))
    open(os.path.join(OUT, "test_fusion.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(OUT, "test_fusion.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "test_scores.npz"), res=res, dino=dino, colour=colour, cur=cur, **{f"hand_{k}": v for k, v in hand_t.items()},
                        **{("fused_" + k.split("hand-made ")[1][0] if k.startswith("mean") else k if k.startswith("net_") else "alone_" + k.split(" ")[1]): v for k, v in scores.items()})


if __name__ == "__main__":
    main()
