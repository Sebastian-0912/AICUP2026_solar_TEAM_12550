"""Report table: held-out results of each hotspot score and of their combinations [training data, labels, every site held out].

Same data, scores and code path as analysis/eo_glare2.py (the v57 decision); nothing is trained except the logistic regression of
the hand-made model, refitted per held-out site as there. Rows:
  each score alone; three-score mean; four-score mean with the hand-made model on thermal inputs only, + glare share (v50),
  + EO brightness (v56), + exclusion rule (v57).
AP is pooled over the 12 sites (true boxes, gray training images); F1 uses the threshold transferred from the other 11 sites.
Output: outputs/report/ablation_heldout.md
Usage (repo root, env AICUP): CUDA_VISIBLE_DEVICES="" python analysis/report_ablation.py
"""
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
OUT = os.path.join(ROOT, "outputs/report")
os.makedirs(OUT, exist_ok=True)


def main():
    import ck_register as R
    import eo_glare_region as GR
    import eo_hint as EH
    import hs_domain as hd
    import mv_hotspot as MVH
    import tta_eval as E
    from dr_bench import ap as AP
    from rc_mae import v45_state
    St = v45_state()
    D, s = St["D"], St["s"]
    Y, G, IMG, stem_ir = D["y"], D["g"], D["img"], D["stem"]
    N = len(Y)
    g_tr, (rows, stems, img, paths, box, rof) = GR.module_glare("train")
    sidx = {x: i for i, x in enumerate(stems)}
    al = MVH.align_train(sorted(set(stem_ir)), {m["stem"]: m["group"] for m in D["meta"]})
    eo_of = np.full(N, -1)
    for k, m in enumerate(D["meta"]):
        ag, a, tx, ty = al[m["stem"]]
        if ag >= 0.85 and m["stem"] in sidx:
            b = m["box"]
            pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
            if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                eo_of[k] = R.hit(pt, box, rof[sidx[m["stem"]]])
    has = eo_of >= 0
    e = np.maximum(eo_of, 0)
    f, _ = EH.feats(rows, "train")
    bz = EH.zin(f[:, 3].astype(float), img)[e] * has
    gl = g_tr[e] * has
    B = dict(np.load(os.path.join(ROOT, "outputs/eo_hint/glare2_train.npz")))
    meta = json.loads(str(np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))["meta"]))
    Fo = hd.extract("gt", ["orig"])[0]["orig"]
    Xz, names = hd.add_z(Fo, meta)
    XJ = np.stack([Xz[:, names.index("gap_z")], Xz[:, names.index("strip_c_hi_z")], np.log1p(Fo[:, hd.NAMES.index("noise")])], 1)

    def fitJ(extra):
        X = np.column_stack([XJ] + extra)
        p = np.zeros(N)
        for site in D["sites"]:
            tr, te = G != site, G == site
            p[te] = hd.make_model("lr").fit(X[tr], Y[tr]).predict_proba(X[te])[:, 1]
        return p
    J0, J1, J2 = fitJ([]), fitJ([gl]), fitJ([gl, np.maximum(bz, 0)])
    R3, Dt, E4 = St["R3"], St["Dt"], s["E4"]
    veto = B["box_cap"] >= 0.2
    four = lambda j: (R3 + Dt + j + E4) / 4
    V = [("ResNet (3 seeds)", R3), ("DINOv3 linear classifier (10 views)", Dt), ("neighbour-comparison network (3 seeds)", E4),
         ("hand-made, thermal inputs only", J0), ("hand-made + glare share", J1), ("hand-made + glare share + EO brightness", J2),
         ("mean of ResNet + DINOv3", (R3 + Dt) / 2), ("mean of ResNet + DINOv3 + network", (R3 + Dt + E4) / 3),
         ("three-score mean (ResNet + DINOv3 + hand-made, thermal only)", (R3 + Dt + J0) / 3),
         ("four-score mean, hand-made thermal only", four(J0)), ("four-score mean, + glare share", four(J1)),
         ("four-score mean, + glare share + EO brightness", four(J2)),
         ("four-score mean, + both EO inputs + exclusion rule (final)", np.where(veto, 0.0, four(J2)))]
    hs_sites = [g for g in D["sites"] if Y[G == g].sum() >= 5]
    L = ["# Held-out results of the hotspot scores [training data, labels, every site held out]", "",
         f"Thermal modules {N:,}, hotspots {int(Y.sum())}; sites {len(D['sites'])}; sites with at least 5 hotspots: " +
         ", ".join(f"{g} ({int(Y[G == g].sum())})" for g in hs_sites) + ".", "",
         "| score | AP pooled | F1 (transferred threshold) | found | missed | false alarms | " + " | ".join(f"AP {g}" for g in hs_sites) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(hs_sites)]
    for name, x in V:
        p = E.transferred(Y, G, x)[4]
        if "exclusion" in name:
            p = p & ~veto
        tp, fp, fn = int((p & Y).sum()), int((p & ~Y).sum()), int((~p & Y).sum())
        L.append(f"| {name} | {AP(Y, x):.4f} | {2 * tp / (2 * tp + fp + fn):.3f} | {tp} | {fn} | {fp} | " +
                 " | ".join(f"{AP(Y[G == g], x[G == g]):.3f}" for g in hs_sites) + " |")
    x = V[-1][1]
    p = E.transferred(Y, G, x)[4] & ~veto
    L += ["", "Final decision per site (hotspots / found / false alarms / normal modules):", ""]
    for g in D["sites"]:
        te = G == g
        L.append(f"- {g}: {int(Y[te].sum())} / {int((p & Y & te).sum())} / {int((p & ~Y & te).sum())} / {int((~Y & te).sum()):,}")
    open(os.path.join(OUT, "ablation_heldout.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
