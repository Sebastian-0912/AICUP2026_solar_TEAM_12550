"""The reflection feature given to the model instead of a hard gate (user's proposal, 2026-12-02) [training data, labels, held-out sites].

Reflection feature of a thermal panel = share of its EO module that lies in a glare region of the EO picture of the same shot
(analysis/eo_glare_region.py), plus a flag 'no EO module found'. Three ways to use it, all fitted on the other sites only:
  J+     the hand-made model J (logistic regression on gap, strip, image noise) gets the reflection feature as a fourth input;
         the four-score mean is formed with J+ in the place of J
  S      a second-stage logistic regression on [logit of the four-score mean, reflection feature], fitted on the held-out scores
         of the other sites; its output replaces the four-score mean
  gate   the hard rule of analysis/eo_gate.py (decision dropped if the feature is >= 0.20), for comparison
Reference: v45's four-score mean (AP 0.9239, transferred F1 0.821).
Output: outputs/eo_hint/glare_learned.md
Usage (repo root, env AICUP): python analysis/eo_glare_learned.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_register as R
import eo_glare_region as GR
import hs_domain as hd
import mv_hotspot as MVH
import tta_eval as E
from dr_bench import ap as AP
from rc_mae import v45_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    St = v45_state()
    D, base, s = St["D"], St["base"], St["s"]
    Y, G, IMG, stem_ir = D["y"], D["g"], D["img"], D["stem"]
    g_tr, (rows, stems, img, paths, box, rof) = GR.module_glare("train")
    sidx = {x: i for i, x in enumerate(stems)}
    al = MVH.align_train(sorted(set(stem_ir)), {m["stem"]: m["group"] for m in D["meta"]})
    eo_of = np.full(len(Y), -1)
    for k, m in enumerate(D["meta"]):
        ag, a, tx, ty = al[m["stem"]]
        if ag >= 0.85 and m["stem"] in sidx:
            b = m["box"]
            pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
            if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                eo_of[k] = R.hit(pt, box, rof[sidx[m["stem"]]])
    has = eo_of >= 0
    gl = g_tr[np.maximum(eo_of, 0)] * has
    meta = json.loads(str(np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))["meta"]))
    Fo = hd.extract("gt", ["orig"])[0]["orig"]
    Xz, names = hd.add_z(Fo, meta)
    XJ = np.stack([Xz[:, names.index("gap_z")], Xz[:, names.index("strip_c_hi_z")], np.log1p(Fo[:, hd.NAMES.index("noise")])], 1)
    XP = np.column_stack([XJ, gl, (~has).astype(float)])
    XQ = np.column_stack([XJ, gl])                                                      # without the 'no EO module found' flag
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    from sklearn.linear_model import LogisticRegression
    J0, J1, S2, J2 = np.zeros(len(Y)), np.zeros(len(Y)), np.zeros(len(Y)), np.zeros(len(Y))
    wj = []
    wts = []
    for site in D["sites"]:
        tr, te = G != site, G == site
        J0[te] = hd.make_model("lr").fit(XJ[tr], Y[tr]).predict_proba(XJ[te])[:, 1]
        m1 = hd.make_model("lr").fit(XP[tr], Y[tr])
        J1[te] = m1.predict_proba(XP[te])[:, 1]
        mq = hd.make_model("lr").fit(XQ[tr], Y[tr])
        J2[te] = mq.predict_proba(XQ[te])[:, 1]
        m2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(np.column_stack([lg(base[tr]), gl[tr], ~has[tr]]), Y[tr])
        S2[te] = m2.predict_proba(np.column_stack([lg(base[te]), gl[te], ~has[te]]))[:, 1]
        wts.append(float(m2.coef_[0][1]))
    four = lambda j: (St["R3"] + St["Dt"] + j + s["E4"]) / 4
    rs = np.random.RandomState(0)
    rows_img = [np.nonzero(IMG == i)[0] for i in range(IMG.max() + 1)]
    boots = [np.concatenate([rows_img[i] for i in rs.randint(0, len(rows_img), len(rows_img))]) for _ in range(500)]
    f0 = E.transferred(Y, G, base)
    L = ["# The reflection feature given to the model, against the hard gate [training data, labels, every site held out]", "",
         f"Reflection feature = share of the EO module in a glare region. Panels with a feature of at least 0.20: {int((gl >= .2).sum())} of {int(has.sum()):,} mapped panels; labelled hotspots among them: {int((Y & (gl >= .2)).sum())}.",
         f"Check: the hand-made model refitted here differs from the stored J by at most {np.abs(J0 - s['J']).max():.4f}.", "",
         "| decision score | AP | change | 90% interval | transferred F1 | hotspots found / missed | false alarms | false alarms in a glare region (of 19 for v45) |", "|---|---|---|---|---|---|---|---|"]
    def row(name, x, pred=None):
        f = E.transferred(Y, G, x) if pred is None else None
        p = f[4] if pred is None else pred
        tp, fp, fn = int((p & Y).sum()), int((p & ~Y).sum()), int((~p & Y).sum())
        d = np.array([AP(Y[ix], x[ix]) - AP(Y[ix], base[ix]) for ix in boots])
        L.append(f"| {name} | {AP(Y, x):.4f} | {AP(Y, x) - AP(Y, base):+.4f} | {np.quantile(d, .05):+.4f} .. {np.quantile(d, .95):+.4f} | {2 * tp / (2 * tp + fp + fn):.3f} | {tp} / {fn} | {fp} | {int((p & ~Y & (gl >= .2)).sum())} |")
    row("v45: four-score mean", base)
    row("J+: reflection feature and the flag 'no EO module found' as inputs of the hand-made model", four(J1))
    row("J+ without the flag: reflection feature only", four(J2))
    row("S: second-stage model on [four-score mean, reflection feature]", S2)
    xg = np.where(gl >= .2, 0.0, base)
    row("hard gate: decision dropped if the feature is at least 0.20", xg, pred=f0[4] & ~(gl >= .2))
    L += ["", f"Weight the second-stage model gives the reflection feature (per held-out site; negative = 'reflection means not a hotspot'): " + ", ".join(f"{w:+.1f}" for w in wts) + ".", ""]
    # ---------------- test: candidate file v50 = v45 with the reflection feature inside the hand-made model, and the gate for the DETECTOR's hotspots
    import collections, time
    import eo_gate as EG
    sb = St["sb"]
    dom, col, is_hs, is_panel, mk = s["dom"], s["colour"], s["is_hs"], s["is_panel"], St["mark"]
    g_te, (rt, st_t, img_t, paths_t, box_t, rof_t) = GR.module_glare("test")
    sid = {x: i for i, x in enumerate(st_t)}
    zt = np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))
    meta_t = json.loads(str(zt["meta"]))
    eo_t = np.load(os.path.join(ROOT, "outputs/xmodal/eo_of.npy")).copy()
    eo_t[~col] = -1
    alg = EG.align_gray(sorted({os.path.basename(d["key"])[:-4] for d, c in zip(dom, col) if not c}))
    for k, (d, c) in enumerate(zip(dom, col)):
        if c:
            continue
        st = os.path.basename(d["key"])[:-4]
        ag, a, tx, ty = alg[st]
        if ag >= 0.85 and st in sid:
            b = meta_t[k]["box"]
            pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
            if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                eo_t[k] = R.hit(pt, box_t, rof_t[sid[st]])
    hast = eo_t >= 0
    glt = g_te[np.maximum(eo_t, 0)] * hast
    Ft = hd.extract("test", ["orig"])[0]["orig"]
    Xzt, names_t = hd.add_z(Ft, meta_t)
    XJt = np.stack([Xzt[:, names_t.index("gap_z")], Xzt[:, names_t.index("strip_c_hi_z")], np.log1p(Ft[:, hd.NAMES.index("noise")])], 1)
    j_chk = hd.make_model("lr").fit(XJ, Y).predict_proba(XJt)[:, 1]
    j_plus = hd.make_model("lr").fit(XQ, Y).predict_proba(np.column_stack([XJt, glt]))[:, 1]
    m, t3, t4, x4 = sb.rule_marks(St["R3"], St["Dt"], J2, s["E4"], St["r3"], St["dt"], j_plus, s["e4"], col)
    m16 = sb.v16_mark()[0]
    fc = is_panel & col
    idx = np.nonzero(fc)[0]
    m = m.copy()
    m[fc] = False
    m[idx[np.argsort(-x4[idx], kind="stable")[:int((m16 & fc).sum())]]] = True
    hot45, hot = is_hs | (is_panel & mk), is_hs | (is_panel & m)
    gate_det = is_hs & hast & (glt >= 0.2)
    sub = St["build"](m)
    for k in np.nonzero(gate_det)[0]:
        d = dom[k]
        o = [q for q in sub[d["key"]] if q["points"] == s["v11"][d["key"]][d["idx"]]["points"]]
        assert len(o) == 1 and o[0]["label"] == "hotspot"
        o[0]["label"] = "solar_panel"
        o[0].pop("reason", None)
    name = f"{time.strftime('%Y%m%d')}_v50_v45-reflection-feature-in-J-plus-detector-gate.json"
    sb.write(sub, name, os.path.join(ROOT, "outputs", "v50"))
    n_ = sb.counts(sub)
    L += ["## Candidate file [test, no labels]", "",
          f"Check: the hand-made model applied to the test boxes differs from the stored test score by at most {np.abs(j_chk - s['j']).max():.4f}; the builder reproduces v45 byte for byte: {St['reproduces_v45']}.",
          f"Test panels with a reflection feature of at least 0.20: {int((glt >= .2).sum())} (gray {int(((glt >= .2) & ~col).sum())}, false colour {int(((glt >= .2) & col).sum())}); their hand-made score: median {np.median(s['j'][glt >= .2]):.2f} before, {np.median(j_plus[glt >= .2]):.2f} with the feature.", "",
          f"`{name}` = v45 with (1) the reflection feature as a fourth input of the hand-made model (learned on the training labels), thresholds on gray images refitted ({t3:.3f} / {t4:.3f}), false-colour count as v45; "
          f"(2) the detector's own hotspots in a glare region (at least 20%) turned into normal panels, because the detector is not retrained.",
          f"Against v45: hotspots added by our scores: gray +{int((hot & ~hot45 & ~col).sum())} / −{int((hot45 & ~hot & ~col).sum())}, false colour +{int((hot & ~hot45 & col).sum())} / −{int((hot45 & ~hot & col).sum())}; "
          f"of the marks v45 had in a glare region ({int((hot45 & ~is_hs & (glt >= .2)).sum())} added by our scores), still marked: {int((hot & ~is_hs & (glt >= .2)).sum())}; detector hotspots removed by the gate: {int(gate_det.sum())}. "
          f"Objects {sum(n_.values()):,} (panel {n_['solar_panel']:,} / hotspot {n_['hotspot']:,} / crack {n_['crack']}). Not uploaded.", ""]
    open(os.path.join(ROOT, "outputs/eo_hint/glare_learned.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
