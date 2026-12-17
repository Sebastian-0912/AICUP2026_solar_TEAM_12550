"""Plan 21, step 3: the v50 rule applied to the scores of a chain folder (analysis/nb_boxes.py + analysis/nb_feats.py), and the file.

The rule is v50's, with the same code (analysis/eo_glare_learned.py, analysis/sub_build.py::rule_marks):
  four scores per thermal row: ResNet (3 seeds), DINOv3 (logit mean of the stored crop and 9 views), hand-made model J with the
  reflection feature, network E4 (3 seeds); gray images: three-score mean >= t3 or four-score mean >= t4 (thresholds from the
  held-out training scores); false-colour images: the detector's hotspots + the same NUMBER of added marks as v50, highest four-score
  mean first; the detector's hotspots whose EO module lies in a glare region (>= 20%) become normal modules; cracks = v50's rows.
File building: labels -> [images whose geometry changed: the rows that the nested-box rules remove on our old outlines (as in v50)
are removed, then rows flagged 'dup' that are normal modules are dropped] -> nested-box removal on the final outlines
(analysis/box_cleanup.py: group / fragment / double) -> glare gate -> [new boxes only: hotspot outlines larger than 3 modules dropped].
Check: the chain on the old boxes (outputs/nb_check) must give the v50 file back, byte for byte.
Outputs: outputs/nb/build.md, outputs/nb/decisions.npz, submissions/<date>_v53_...json (never overwritten)
Usage (repo root, env AICUP): python analysis/nb_build.py [--name <file name>]
"""
import argparse, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb_boxes as NB
import nb_feats as NF

ROOT = NF.ROOT


def train_side():
    """the training-side scores of v50 (analysis/eo_glare_learned.py lines 29-62): J+ held out per site, and the inputs of the all-sites J+"""
    import ck_register as R
    import eo_glare_region as GR
    import hs_domain as hd
    import mv_hotspot as MVH
    from rc_mae import v45_state
    St = v45_state()
    D = St["D"]
    Y, G, stem_ir = D["y"], D["g"], D["stem"]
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
    XQ = np.column_stack([XJ, gl])
    # second EO input (--bright, analysis/eo_more_learned.py 'glare + bright_pos'): how much brighter the EO module is than the other modules of its EO image
    import eo_hint as EH
    f, _ = EH.feats(rows, "train")
    bz = np.maximum(EH.zin(f[:, 3].astype(float), img), 0)[np.maximum(eo_of, 0)] * has          # only 'brighter than the others' counts (the side that carries the gain)
    XB = np.column_stack([XQ, bz])
    J2, JB = np.zeros(len(Y)), np.zeros(len(Y))
    for site in D["sites"]:
        tr, te = G != site, G == site
        J2[te] = hd.make_model("lr").fit(XQ[tr], Y[tr]).predict_proba(XQ[te])[:, 1]
        JB[te] = hd.make_model("lr").fit(XB[tr], Y[tr]).predict_proba(XB[te])[:, 1]
    return dict(St=St, Y=Y, XQ=XQ, J2=J2, XB=XB, JB=JB)


VETO = 0.2


def decide(out, T, bright=False, veto=False, reflect=None, multiview=False, cleanj=False, cap=0, pv=0.0, pvonly=False):
    """-> dict of per-row arrays for the chain folder: scores, marks, gate, labels"""
    import hs_domain as hd
    import sub_build as sb
    import tta_eval as E
    St, Y = T["St"], T["Y"]
    s = St["s"]
    rows, _ = NF.load_rows(out)
    _, _, meta = NF.load_set(out)
    N = len(rows)
    base = json.load(open(os.path.join(out, "base.json"), encoding="utf-8"))
    lab = np.array([base[r["key"]][r["idx"]]["label"] for r in rows])
    is_hs, is_panel = lab == "hotspot", lab == "solar_panel"
    col = np.array([r["colour"] for r in rows])
    dead = np.array([r["dup"] or m.get("nocrop", False) for r, m in zip(rows, meta)])
    Rh, Dh, Eh, XBtr, JBh, cut_share = St["R3"], St["Dt"], s["E4"], T["XB"], T["JB"], None
    if reflect:                                                                         # plan 22: every score on the cleaned crop, reflection-aware models (analysis/rf_test.py); reflect = (arm, arm of E4, guard)
        import rf_test as RT
        assert bright, "the reflection module is built on v56's hand-made model (two EO inputs)"
        r3, e4, dt, F, cut_share = RT.scores(out, reflect[0], reflect[1], Y)
        ES = np.load(os.path.join(ROOT, "outputs/reflect/eval_scores.npz"))               # the held-out training scores of the same models (analysis/rf_eval.py)
        Rh, Dh, Eh, XBtr, JBh = ES["R_" + reflect[0]], ES["Dt_" + reflect[0]], ES["E4_" + reflect[1]], ES["XBc"], ES["Jc"]
    else:
        r3 = np.mean([np.load(os.path.join(out, f"resnet_s{k}.npy")) for k in NF.SEEDS], 0).astype(np.float64)
        e4 = np.mean([np.load(os.path.join(out, f"e4_s{k}.npy")) for k in NF.SEEDS], 0).astype(np.float64)
        P = E.fit_params(np.concatenate([E.dload("IR_gt"), E.dload("IR_gt_iron")]), np.concatenate([Y, Y]))
        Lt = {v: E.logit(P, np.load(os.path.join(out, "dino", v + ".npy")).astype(np.float32)) for v in ["t0"] + NF.G9}
        dt = E.agg(Lt, NF.G9, "logit")
        F = np.load(os.path.join(out, "feat_test.npz"))["orig"]
    if cleanj:                                                                          # v58: only the hand-made model takes the reflection removal (measures on the cleaned crop, refitted); networks as stored
        import rf_test as RT
        assert bright and not reflect
        F = RT.feat_clean(out)
        ES = np.load(os.path.join(ROOT, "outputs/reflect/eval_scores.npz"))
        XBtr, JBh = ES["XBc"], ES["Jc"]
    live = np.nonzero(~dead)[0]
    Xz, names = hd.add_z(F[live], [meta[i] for i in live])                                # in-image statistics over the real modules only
    XJt = np.zeros((N, 3))
    XJt[live] = np.stack([Xz[:, names.index("gap_z")], Xz[:, names.index("strip_c_hi_z")], np.log1p(F[live, hd.NAMES.index("noise")])], 1)
    eo_of = np.load(os.path.join(out, "eo_of.npy"))
    hast = eo_of >= 0
    glt = np.load(os.path.join(out, "glare_eo.npy"))[np.maximum(eo_of, 0)] * hast
    if bright:                                                                          # J with two EO inputs: glare region + brightness against the image's other modules
        import eo_hint as EH
        _, erows = NF.load_rows(out)
        mv = np.load(os.path.join(out, "eo_medv.npy")).astype(float)
        el = np.array([not r["dup"] for r in erows])
        _, eimg = np.unique([r["key"] for r in erows], return_inverse=True)
        bz_e = np.zeros(len(erows))
        bz_e[el] = np.maximum(EH.zin(mv[el], eimg[el]), 0)
        bzt = bz_e[np.maximum(eo_of, 0)] * hast
        j_plus = hd.make_model("lr").fit(XBtr, Y).predict_proba(np.column_stack([XJt, glt, bzt]))[:, 1]
        J_held = JBh
    else:
        j_plus = hd.make_model("lr").fit(T["XQ"], Y).predict_proba(np.column_stack([XJt, glt]))[:, 1]
        J_held = T["J2"]
    m, t3, t4, x4 = sb.rule_marks(Rh, Dh, J_held, Eh, r3, dt, j_plus, e4, col)
    n_fc = int((sb.v16_mark()[0] & s["is_panel"] & s["colour"]).sum())                    # the false-colour count of v16 / v45 / v50
    fc = is_panel & col & ~dead
    idx = np.nonzero(fc)[0]
    m = m.copy()
    m[is_panel & col] = False
    xr = x4
    if multiview:                                                                       # false colour ranked by the mean over the frames that show the same module (analysis/mv_nb.py)
        import mv_hotspot as MVH
        import mv_nb as MN
        xr = MVH.averaged(x4, {i: v for i, v in MN.views(out).items() if not dead[i]})
    m[idx[np.argsort(-xr[idx], kind="stable")[:n_fc]]] = True
    m &= ~dead
    gate = is_hs & hast & (glt >= 0.2)
    bgv = np.zeros(N, bool)
    if veto:                                                                            # v57: the row's own box, carried into the EO image, lies in a glare region -> never a hotspot
        bgv = (np.load(os.path.join(out, "box_glare.npz"))["box_cap"] >= VETO) & ~col    # gray only: validated on training (gray); the 3 false-colour cases on test are weak sheen with a default alignment
    if reflect and reflect[2]:                                                          # guard of the module: too much of the module removed to judge it (gray only, like the v57 check it replaces)
        bgv = (cut_share >= reflect[2]) & ~col
    vm, vd = m & is_panel & bgv, is_hs & bgv & ~gate
    mark, gate = m & ~bgv, gate | (is_hs & bgv)
    capped = np.zeros(N, bool)
    if cap:                                                                             # v61: at most `cap` hotspots per false-colour image (training: an image holds 1, at most 2), best ranking score first
        hot = ((is_hs & ~gate) | (is_panel & mark)) & col & ~dead
        keys = np.array([r["key"] for r in rows])
        for k in np.unique(keys[hot]):
            ix = np.nonzero(hot & (keys == k))[0]
            if len(ix) > cap:
                capped[ix[np.argsort(-xr[ix], kind="stable")[cap:]]] = True
        mark = mark & ~capped
        gate = gate | (is_hs & capped)
    pv_add = np.zeros(N, bool)
    if pv:                                                                              # v62: false-colour modules where the PV-HSD hot-spot detector (analysis/pv_probe.py) fires >= pv become hotspots too (additions only)
        R = np.load(os.path.join(ROOT, "outputs/pvhsd/test_l.npz"))["s"]
        pv_add = is_panel & col & ~dead & (R >= pv) & ~mark
        mark = mark | pv_add
        if pvonly:                                                                      # v63: false colour = PV-HSD detector only (our false-colour marks and detector hotspots below pv are dropped; gray unchanged)
            drop = col & ~dead & (R < pv)
            pv_drop = drop & ((is_panel & mark) | (is_hs & ~gate))
            mark = mark & ~drop
            gate = gate | (is_hs & drop)
    pv_drop = pv_drop if (pv and pvonly) else np.zeros(N, bool)
    return dict(rows=rows, base=base, is_hs=is_hs, is_panel=is_panel, col=col, dead=dead, r3=r3, e4=e4, dt=dt, j=j_plus, x4=x4, mark=mark, strip_z=XJt[:, 1],
                glt=glt, gate=gate, t3=t3, t4=t4, n_fc=n_fc, veto_mark=vm, veto_det=vd, capped=capped, pv_add=pv_add, pv_drop=pv_drop)


def build(dec, post_new):
    import sub_build as sb
    from box_cleanup import cleanup
    from tiou import to_poly
    from tm_outlines import drop_big_hotspots
    rows, base = dec["rows"], dec["base"]
    _, erows = NF.load_rows(dec["out"])
    sub = {k: [dict(o, _i=i) for i, o in enumerate(v)] for k, v in base.items()}
    add, far = NB.crack_rows()
    for (k, i), sentence in add.items():
        o = sub[k][i]
        assert "/EO/" in k and o["label"] == "solar_panel", (k, i, o["label"])
        o["label"], o["reason"] = "crack", sentence
    for k, i in far:
        o = sub[k][i]
        assert o["label"] == "crack", (k, i, o["label"])
        o["label"] = "solar_panel"
        o.pop("reason", None)
    for i, r in enumerate(rows):
        if dec["is_panel"][i] and dec["mark"][i]:
            o = sub[r["key"]][r["idx"]]
            o["label"] = "hotspot"
            o["reason"] = sb.BYPASS if dec["strip_z"][i] >= sb.STRIP_THR else sb.SPOT
    dup = {(r["key"], r["idx"]) for r in rows + erows if r["dup"]}
    gate = {(rows[i]["key"], rows[i]["idx"]) for i in np.nonzero(dec["gate"])[0]}
    n = dict(old_rules=0, dup=0, cleanup=0, gate=0, big=0)
    src = {(r["key"], r["idx"]): r["src"] for r in rows + erows}
    v11 = sb.scores()["v11"]
    for k, objs in sub.items():
        if post_new and any(src[(k, o["_i"])] != "ours" or (k, o["_i"]) in dup for o in objs):       # an image whose geometry changed
            # (1) the nested-box rules on OUR geometry, as in v50: a row they remove there stays removed (validated on training: such boxes score 0)
            m0 = len(v11[k])
            c0, _ = cleanup([to_poly(o["points"]) for o in v11[k]], [o["label"] for o in objs[:m0]])
            d0 = {i for i, v in c0.items() if v in sb.RULES}
            assert all(objs[i]["label"] == "solar_panel" for i in d0)
            n["old_rules"] += len(d0)
            objs = [o for o in objs if o["_i"] not in d0]
            # (2) our boxes that lie inside the teammate's outlines
            keep = [o for o in objs if not ((k, o["_i"]) in dup and o["label"] == "solar_panel")]
            n["dup"] += len(objs) - len(keep)
            objs = keep
        c, _ = cleanup([to_poly(o["points"]) for o in objs], [o["label"] for o in objs])
        drop = {i for i, v in c.items() if v in sb.RULES}
        assert all(objs[i]["label"] == "solar_panel" for i in drop)
        n["cleanup"] += len(drop)
        objs = [o for i, o in enumerate(objs) if i not in drop]
        for o in objs:
            if (k, o["_i"]) in gate:
                assert o["label"] == "hotspot", (k, o["_i"])
                o["label"] = "solar_panel"
                o.pop("reason", None)
                n["gate"] += 1
        objs = [{q: v for q, v in o.items() if q != "_i"} for o in objs]
        if post_new:
            objs, nb = drop_big_hotspots(objs)
            n["big"] += nb
        sub[k] = objs
    return sub, n


def main():
    import csv
    import sub_build as sb
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="20261203_v55_v50-method-rerun-on-teammate-sam2-sam3-outlines.json")
    ap.add_argument("--bright", action="store_true", help="hand-made model with a second EO input: the EO module's brightness against the other modules of its image (v56)")
    ap.add_argument("--out", default="outputs/nb2", help="chain folder of the new boxes (outputs/nb2 = the teammate's second file, v55; outputs/nb = his first file, v53)")
    ap.add_argument("--veto", action="store_true", help="a gray thermal row whose box, carried into the EO image, lies at least 20%% in a glare region (capped threshold, analysis/eo_glare2.py) is never a hotspot (v57)")
    ap.add_argument("--cleanj", action="store_true", help="hand-made model on crops with the EO glare area removed (analysis/rf_mask.py, rf_test.py::feat_clean), refitted on cleaned training measures; networks unchanged")
    ap.add_argument("--mv", action="store_true", help="false-colour modules ranked by the four-score mean averaged over the frames that show the same module (analysis/mv_nb.py --stage links first)")
    ap.add_argument("--reflect", nargs=3, metavar=("ARM", "E4_ARM", "GUARD"), help="plan 22: reflection-aware models of analysis/rf_train.py (arm of ResNet / DINOv3, arm of E4) on cleaned crops, "
                    "guard = removed share from which a gray row is never a hotspot (0 = no guard); replaces --veto")
    ap.add_argument("--pv", type=float, default=0.0, help="false-colour modules with a PV-HSD detector score >= this become hotspots in addition (analysis/pv_probe.py --set test first); 0 = off (v62: 0.4)")
    ap.add_argument("--pvonly", action="store_true", help="with --pv: false-colour hotspots are exactly the PV-HSD modules >= pv; our false-colour marks and detector hotspots below it are dropped (v63); gray unchanged")
    ap.add_argument("--cap", type=int, default=0, help="at most this many hotspots per false-colour image (detector and added), highest ranking score kept; 0 = no cap (v61: 2)")
    a = ap.parse_args()
    reflect = (a.reflect[0], a.reflect[1], float(a.reflect[2])) if a.reflect else None
    assert not (reflect and a.veto), "--reflect has its own guard"
    T = train_side()
    L = ["# Plan 21: the v50 method on the new boxes [test, no labels]", ""]
    # ---- check: the chain on the old boxes gives v50 back
    old = decide(os.path.join(ROOT, "outputs/nb_check"), T)
    old["out"] = os.path.join(ROOT, "outputs/nb_check")
    sub_old, n_old = build(old, post_new=False)
    f50 = glob.glob(os.path.join(ROOT, "submissions/*_v50_*.json"))[0]
    v50 = json.load(open(f50, encoding="utf-8"))
    same = sb.text(sub_old) == open(f50, encoding="utf-8").read()
    hs = lambda s: {(k, json.dumps(o["points"])) for k, v in s.items() for o in v if o["label"] == "hotspot"}
    chk = json.load(open(os.path.join(ROOT, "outputs/nb_check/check.json")))
    L += ["## Check: the new code on the old boxes", "",
          f"File built from the check chain identical to v50, byte for byte: **{same}**. Hotspots only in one of the two files: {len(hs(sub_old) ^ hs(v50))} "
          f"(objects {sum(len(v) for v in sub_old.values()):,} against {sum(len(v) for v in v50.values()):,}).", "",
          "Recomputed arrays against the stored arrays of the v50 chain: `" + json.dumps(chk) + "`", ""]
    # ---- the new boxes
    out = os.path.join(ROOT, a.out)
    new = decide(out, T, bright=a.bright, veto=a.veto, reflect=reflect, multiview=a.mv, cleanj=a.cleanj, cap=a.cap, pv=a.pv, pvonly=a.pvonly)
    tag = ("_bright" if a.bright else "") + ("_veto" if a.veto else "") + (f"_reflect{reflect[0]}{reflect[1]}g{int(reflect[2] * 100)}" if reflect else "") + ("_cleanj" if a.cleanj else "") + ("_mv" if a.mv else "") + (f"_cap{a.cap}" if a.cap else "") + (f"_pv{int(a.pv * 100)}" if a.pv else "") + ("only" if a.pvonly else "")
    if a.pvonly:
        L += [f"**False colour = PV-HSD only: our false-colour hotspots without a detection >= {a.pv} are dropped.** Dropped: {int(new['pv_drop'].sum())}.", ""]
    if a.pv:
        L += [f"**PV-HSD detector (external, ironbow DJI hot-spot boxes): false-colour modules with a detection of confidence >= {a.pv} centred in the box become hotspots too.** Added: {int(new['pv_add'].sum())}.", ""]
    if a.cap:
        cp = new["capped"]
        L += [f"**Cap: at most {a.cap} hotspots per false-colour image, highest ranking score kept.** Removed: added marks {int((cp & new['is_panel']).sum())}, detector hotspots {int((cp & new['is_hs']).sum())}.", ""]
    if a.cleanj:
        L += ["**Hand-made model on cleaned crops: thermal pixels under the EO glare map (carried into the thermal image) are removed before its measures are taken; refitted on cleaned training measures. Networks unchanged.**", ""]
    if a.mv:
        L += ["**Multi-view: false-colour modules are ranked by the four-score mean averaged over the frames that show the same module (same number of marks).**", ""]                                                # outputs of the --bright run do not overwrite those of the plain run
    if a.bright:
        L += ["**Hand-made model with two EO inputs (glare region + brightness against the image's other modules); the check above is the plain v50 rule.**", ""]
    if a.veto:
        vm, vd, c_ = new["veto_mark"], new["veto_det"], new["col"]
        L += [f"**Veto, gray thermal only: the row's box carried into the EO image lies at least {VETO:.0%} in a glare region (capped threshold).** Hotspot decisions removed by it: "
              f"marks of the four-score rule {int(vm.sum())} (gray {int((vm & ~c_).sum())}, false colour {int((vm & c_).sum())}), detector hotspots {int(vd.sum())} "
              f"(gray {int((vd & ~c_).sum())}, false colour {int((vd & c_).sum())}; not counting those the glare gate of v50 already removes).", ""]
        np.save(os.path.join(out, "veto_rows.npy"), np.nonzero(vm | vd)[0])
    if reflect:
        vm, vd, c_ = new["veto_mark"], new["veto_det"], new["col"]
        L += [f"**Reflection module (plan 22): scores on cleaned crops, ResNet / DINOv3 layer of arm {reflect[0]}, E4 of arm {reflect[1]}, hand-made model on cleaned measures.** "
              + (f"Guard: a gray row with at least {reflect[2]:.0%} of its module removed is never a hotspot; hotspot decisions removed by it: marks {int(vm.sum())}, detector hotspots {int(vd.sum())}." if reflect[2] else "No guard."), ""]
    new["out"] = out
    sub, n = build(new, post_new=True)
    rows = new["rows"]
    N0 = len(old["rows"])
    tilt = {f"test/{r['modality']}/image/{r['image']}.jpg": float(r["tilt"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs/boxrisk/per_image.csv")))}
    src = np.array([r["src"] for r in rows])
    tl = np.array([tilt[r["key"]] >= 5 for r in rows])
    hot_old = old["is_hs"] | (old["is_panel"] & old["mark"])
    hot_old = hot_old & ~old["gate"]
    hot_new = (new["is_hs"] | (new["is_panel"] & new["mark"])) & ~new["gate"]
    ho = np.zeros(len(rows), bool)
    ho[:N0] = hot_old
    col = new["col"]
    L += ["## The new boxes", "",
          f"Thermal rows {len(rows):,}: his outline {int((src == 'tm').sum()):,}, ours {int((src == 'ours').sum()):,} (of these flagged duplicate {int(np.array([r['dup'] for r in rows]).sum())}), new {int((src == 'added').sum())}. "
          f"Thresholds on gray {new['t3']:.3f} / {new['t4']:.3f} (from training, unchanged); false-colour marks added {new['n_fc']}.",
          f"File building: nested-box rules on our outlines in changed images {n['old_rules']}, our boxes inside his outlines dropped {n['dup']}, nested-box rules on the final outlines {n['cleanup']}, "
          f"glare gate {n['gate']}, oversized hotspots {n['big']}.", "",
          "| thermal rows | n | hotspot in v50 (= v52) | hotspot now | kept | added | removed |", "|---|---|---|---|---|---|---|"]
    for name, g in (("gray, box unchanged", ~col & (src == "ours")), ("gray, his outline, upright image", ~col & (src == "tm") & ~tl), ("gray, his outline, tilted image", ~col & (src == "tm") & tl),
                    ("false colour, box unchanged", col & (src == "ours")), ("false colour, his outline", col & (src == "tm")), ("new rows", src == "added"), ("all", np.ones(len(rows), bool))):
        L.append(f"| {name} | {int(g.sum()):,} | {int((ho & g).sum())} | {int((hot_new & g).sum())} | {int((ho & hot_new & g).sum())} | {int((~ho & hot_new & g).sum())} | {int((ho & ~hot_new & g).sum())} |")
    from scipy.stats import spearmanr
    L += ["", "| score, rows with his outline | mean absolute change, upright | tilted | rank correlation old / new, upright | tilted |", "|---|---|---|---|---|"]
    tm0 = (src == "tm")[:N0]
    for nm in ("r3", "dt", "j", "e4", "x4"):
        o_, n_ = old[nm], new[nm][:N0]
        u, t = tm0 & ~tl[:N0], tm0 & tl[:N0]
        L.append(f"| {dict(r3='ResNet', dt='DINOv3', j='hand-made J+', e4='network E4', x4='four-score mean')[nm]} | {np.abs(o_ - n_)[u].mean():.4f} | {np.abs(o_ - n_)[t].mean():.4f} | "
                 f"{spearmanr(o_[u], n_[u])[0]:.3f} | {spearmanr(o_[t], n_[t])[0]:.3f} |")
    un = (src == "ours")[:N0] & ~np.array([r["dup"] for r in rows])[:N0]
    L += ["", f"Rows whose box did not change: largest change of the four-score mean {np.abs(old['x4'] - new['x4'][:N0])[un].max():.4f} "
          f"(their in-image statistics change where other rows of the image changed)."]
    np.savez_compressed(os.path.join(out, f"decisions{tag}.npz"), hot_old=ho, hot_new=hot_new, x4_old=np.r_[old["x4"], np.full(len(rows) - N0, np.nan)], x4_new=new["x4"], src=src, tilted=tl,
                        **{k + "_old": np.r_[old[k], np.full(len(rows) - N0, np.nan)] for k in ("r3", "dt", "j", "e4")},
                        **{k: new[k] for k in ("r3", "dt", "j", "e4", "glt", "gate", "mark", "is_hs", "is_panel", "col", "dead")})
    cnt = sb.counts(sub)
    ck = lambda s_: sorted((k, json.dumps(o, ensure_ascii=False)) for k, v in s_.items() for o in v if o["label"] == "crack")
    L += ["", f"File `{a.name}`: objects {sum(cnt.values()):,} (module {cnt['solar_panel']:,} / hotspot {cnt['hotspot']:,} / crack {cnt['crack']}); crack objects identical to v50: {ck(sub) == ck(v50)}.", ""]
    if same:
        sb.write(sub, a.name, os.path.join(ROOT, "outputs", a.name.split("_")[1]))
    else:
        L.append("**The check failed: no file written.**")
    open(os.path.join(out, f"build{tag}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
