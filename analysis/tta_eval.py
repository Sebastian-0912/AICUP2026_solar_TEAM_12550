"""plan/16: test-time augmentation of the frozen DINOv3 branch - labelled evaluation and the test diagnostic.

Nothing is trained on new data: for every held-out site the linear layer is refitted exactly as analysis/p0_validation.py did
(dino_cls.fit recipe on the stored features of the other 11 sites, original + brightness-remapped copies) and must reproduce the
stored held-out scores (T0). A view's score = that layer applied to the features of the view (analysis/tta_views.py).
  B  sensitivity: every view against the stored crop (feature cosine, logit and probability change, decisions that flip)
  C  aggregation A0..A8 (each contains the stored crop), probability mean and logit mean
  E  DINOv3 alone, every site held out [held-out, 12 sites, true boxes]
  F  four-score mean (ResNet + DINOv3 view-average + hand-made J + network E4) / 4, nothing else changed
Declared before any result:
  A8 = the stored crop + all views of the families (A1..A7) that lose neither AP nor transferred F1 of the four-score mean on the
       screening sites G02 / G04 / G09 (exploratory selection: these sites are part of the 12).
  averaging used for A8 and for a candidate = the one (probability or logit) with the higher mean four-score AP over A1..A7 on the
       screening sites.
  transferred F1 = threshold of a site taken as the best pooled-F1 threshold of the other 11 held-out sites (cross-fold, not nested:
       the networks ResNet and E4 of the other folds have seen the site).
  candidate for an upload = the variant with the highest four-score AP on 12 sites among those that lose neither AP nor transferred
       F1 against A0 there. Training judges gray images only; false colour can only be judged by the leaderboard.
Outputs: outputs/plan16/ label.md, label.json, gt_scores.npz (logit per view, row-aligned with outputs/crops/IR/gt.npz),
         label_posthoc.md, test_<variant>_<averaging>.md, test_scores_<variant>_<averaging>.npz
Usage (repo root, env AICUP): python analysis/tta_eval.py --stage label
                              python analysis/tta_eval.py --stage combo                             (post hoc combinations G6, G9)
                              python analysis/tta_eval.py --stage test --variant A7 --agg logit --ver v28   (after tta_views.py --set test)
"""
import argparse, collections, csv, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sub_build as sb
from dr_bench import ROOT, SCREEN, ap as avg_prec, evaluate, load
from dr_fusion import best_thr
from tta_views import FLIP, GEO, OUT, PHOTO, VIEWS

FAM = {"A0": [], "A1": FLIP, "A2": ["b-5", "b+5"], "A3": ["b-10", "b+10"], "A4": ["c0.9", "c1.1"], "A5": ["g0.9", "g1.1"], "A6": ["tx-", "tx+", "ty-", "ty+"], "A7": ["s+", "s-"]}
FAM_NAME = {"A0": "stored crop only", "A1": "flips and 180 degree rotation", "A2": "brightness -5 / +5", "A3": "brightness -10 / +10", "A4": "contrast x0.9 / x1.1", "A5": "gamma 0.9 / 1.1",
            "A6": "box moved by 2%", "A7": "box grown / shrunk by 2%", "A8": "combination of the families that passed"}
POST = {"G6": FAM["A6"] + FAM["A7"], "G9": FAM["A1"] + FAM["A6"] + FAM["A7"]}   # combinations made AFTER the declared results were seen (see stage combo)
POST_NAME = {"G6": "box moved + grown / shrunk (6 views)", "G9": "flips + box moved + grown / shrunk (9 views)"}
sig = lambda x: 1 / (1 + np.exp(-x))
dload = lambda name: np.load(os.path.join(ROOT, "outputs/dino", name + ".npz"))["feat"].astype(np.float32)
feat = lambda s, v: np.load(os.path.join(OUT, "feat", s, v + ".npy")).astype(np.float32)


def fit_params(X, y, wd=1e-3, steps=400):
    """dino_cls.fit, returning the layer instead of a predict function"""
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Xt = torch.from_numpy((X - mu) / sd).cuda()
    yt = torch.from_numpy(y.astype(np.float32)).cuda()
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros(1, device="cuda", requires_grad=True)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6), device="cuda")
    opt = torch.optim.Adam([w, b], lr=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(Xt @ w + b, yt) + wd * (w ** 2).sum()
        loss.backward()
        opt.step()
    return mu, sd, w.detach(), b.detach()


def logit(P, Z):
    mu, sd, W, B = P
    with torch.no_grad():
        return (torch.from_numpy((Z - mu) / sd).cuda() @ W + B).cpu().numpy().astype(np.float64)


def agg(Lg, views, how):
    S = np.stack([Lg[v] for v in ["t0"] + list(views)])
    return sig(S).mean(0) if how == "prob" else sig(S.mean(0))


def transferred(Y, G, s4):
    """-> F1, tp, fp, fn, predictions with a threshold per site from the other sites"""
    pred = np.zeros(len(Y), bool)
    for s in sorted(set(G)):
        m = G == s
        pred[m] = s4[m] >= best_thr(Y[~m], s4[~m])
    tp, fp, fn = int((pred & Y).sum()), int((pred & ~Y).sum()), int((~pred & Y).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn, pred


def stage_label():
    D = load()
    Y, G, IMG = D["y"], D["g"], D["img"]
    s = sb.scores()
    R, Dref, J, E4 = s["R"], s["D"], s["J"], s["E4"]
    Dg, Di = dload("IR_gt"), dload("IR_gt_iron")
    F = {v: feat("gt", v) for v in VIEWS}
    assert np.abs(F["t0"] - Dg).max() == 0
    Lg = {v: np.zeros(len(Y)) for v in VIEWS}
    for site in D["sites"]:
        tr, te = G != site, G == site
        P = fit_params(np.concatenate([Dg[tr], Di[tr]]), np.concatenate([Y[tr], Y[tr]]))
        for v in VIEWS:
            Lg[v][te] = logit(P, F[v][te])
        print("fold", site, "done", flush=True)
    d0 = float(np.abs(sig(Lg["t0"]) - Dref).max())
    np.savez_compressed(os.path.join(OUT, "gt_scores.npz"), **{v: Lg[v].astype(np.float32) for v in VIEWS})
    size = np.array([np.sqrt(max(m["box"][2] - m["box"][0], 1) * max(m["box"][3] - m["box"][1], 1)) for m in D["meta"]])
    p0 = sig(Lg["t0"])
    L = ["# Plan 16: test-time augmentation of the DINOv3 branch, labelled evaluation [training data, every site held out]", "",
         f"**T0 reproduction.** Features of the stored crops recomputed: identical to the stored features (largest difference 0). The 12 linear layers refitted with the "
         f"original recipe: held-out probabilities differ from the stored ones by at most {d0:.6f}. 26,698 panels, 444 hotspots.", "",
         "## B. Sensitivity: one view against the stored crop", "",
         "| view | feature cosine: median / lowest 1% | logit change: median size / 90% / 99% | mean signed logit change: hotspots / normal panels | probability change: mean / 99% | "
         "decisions that flip at 0.5 | at 0.18 | AP of the view alone (stored crop: " + f"{avg_prec(Y, Lg['t0']):.3f}) |", "|---|---|---|---|---|---|---|---|"]
    res = dict(t0_max_abs_diff=d0, views={}, variants={})
    n0 = np.linalg.norm(F["t0"], axis=1)
    for v in VIEWS[1:]:
        cos = (F[v] * F["t0"]).sum(1) / (np.linalg.norm(F[v], axis=1) * n0 + 1e-9)
        dl = Lg[v] - Lg["t0"]
        dp = np.abs(sig(Lg[v]) - p0)
        r = dict(cos_med=float(np.median(cos)), cos_p1=float(np.quantile(cos, 0.01)), dl_med=float(np.median(np.abs(dl))), dl_p90=float(np.quantile(np.abs(dl), 0.9)),
                 dl_p99=float(np.quantile(np.abs(dl), 0.99)), dl_hot=float(dl[Y].mean()), dl_norm=float(dl[~Y].mean()), dp_mean=float(dp.mean()), dp_p99=float(np.quantile(dp, 0.99)),
                 flip05=int(((sig(Lg[v]) >= 0.5) != (p0 >= 0.5)).sum()), flip018=int(((sig(Lg[v]) >= 0.18) != (p0 >= 0.18)).sum()), ap=avg_prec(Y, Lg[v]))
        res["views"][v] = r
        L.append(f"| {v} | {r['cos_med']:.4f} / {r['cos_p1']:.4f} | {r['dl_med']:.2f} / {r['dl_p90']:.2f} / {r['dl_p99']:.2f} | {r['dl_hot']:+.2f} / {r['dl_norm']:+.2f} | "
                 f"{r['dp_mean']:.4f} / {r['dp_p99']:.3f} | {r['flip05']:,} | {r['flip018']:,} | {r['ap']:.3f} |")
    rng_all = {k: np.ptp(np.stack([Lg[v] for v in ["t0"] + vs]), 0) for k, vs in FAM.items() if vs}
    q = np.quantile(size, [1 / 3, 2 / 3])
    strata = [("all panels", np.ones(len(Y), bool)), ("hotspots", Y), ("normal panels", ~Y), (f"small (side < {q[0]:.0f} px)", size < q[0]), (f"medium", (size >= q[0]) & (size < q[1])),
              (f"large (side >= {q[1]:.0f} px)", size >= q[1]), ("stored score < 0.1", p0 < 0.1), ("stored score 0.1 to 0.5", (p0 >= 0.1) & (p0 < 0.5)), ("stored score >= 0.5", p0 >= 0.5)]
    L += ["", "Spread of the logit over the views of one family (largest minus smallest, median over the panels of the row's group):", "",
          "| panels | number | " + " | ".join(f"{k} {FAM_NAME[k]}" for k in rng_all) + " |", "|---|---" * 1 + "|---" * len(rng_all) + "|"]
    for name, m in strata:
        L.append(f"| {name} | {int(m.sum()):,} | " + " | ".join(f"{np.median(rng_all[k][m]):.2f}" for k in rng_all) + " |")
    # does a large spread go with errors? (labelled, DINOv3 alone at 0.5)
    tot = np.ptp(np.stack([Lg[v] for v in VIEWS]), 0)
    wrong = (p0 >= 0.5) != Y
    hi = tot >= np.quantile(tot, 0.9)
    L += ["", f"Spread over all 18 views and errors of DINOv3 alone at 0.5: the 10% of panels with the largest spread hold {wrong[hi].sum():,} of {wrong.sum():,} errors "
          f"(error rate {wrong[hi].mean():.1%} against {wrong[~hi].mean():.1%} in the rest).", ""]
    res["spread_vs_error"] = dict(err_hi=int(wrong[hi].sum()), err_all=int(wrong.sum()), rate_hi=float(wrong[hi].mean()), rate_rest=float(wrong[~hi].mean()))

    # ---- C / E / F ----
    def measure(d):
        s4 = (R + d + J + E4) / 4
        f1t, tp, fp, fn, pred = transferred(Y, G, s4)
        e, e4, es, e4s = evaluate(d), evaluate(s4), evaluate(np.where(np.isin(G, SCREEN), d, np.nan)), evaluate(np.where(np.isin(G, SCREEN), s4, np.nan))
        m = np.isin(G, SCREEN)
        f1ts = transferred(Y[m], G[m], s4[m])[0]
        return dict(d=d, s4=s4, pred=pred, dino=e, ens=e4, f1t=f1t, tp=tp, fp=fp, fn=fn, macro=float(np.mean([e[f"AP_G0{i}"] for i in (1, 2, 3, 4)])),
                    scr_ap=es["AP"], scr_ens_ap=e4s["AP"], scr_f1t=f1ts)
    V = {}
    for k, vs in FAM.items():
        for how in (("logit",) if k == "A0" else ("prob", "logit")):
            V[(k, how)] = measure(agg(Lg, vs, how))
    base = V[("A0", "logit")]
    how8 = max(("prob", "logit"), key=lambda h: np.mean([V[(k, h)]["scr_ens_ap"] for k in FAM if k != "A0"]))
    passed = [k for k in FAM if k != "A0" and V[(k, how8)]["scr_ens_ap"] >= base["scr_ens_ap"] and V[(k, how8)]["scr_f1t"] >= base["scr_f1t"]]
    if passed:
        V[("A8", how8)] = measure(agg(Lg, sum((FAM[k] for k in passed), []), how8))
    rs = np.random.RandomState(0)
    rows_of = collections.defaultdict(list)
    for i, k in enumerate(IMG):
        rows_of[k].append(i)
    rows_of = [np.array(v) for v in rows_of.values()]
    draws = [np.concatenate([rows_of[j] for j in rs.randint(0, len(rows_of), len(rows_of))]) for _ in range(400)]
    b0 = np.array([avg_prec(Y[d], base["s4"][d]) for d in draws])
    L += ["## C / E. DINOv3 alone with averaged views [held-out, 12 sites]", "",
          "| variant | views | averaging | pooled AP | macro AP of the 4 hotspot sites | G01 | G02 | G03 | G04 | best F1 (upper bound) | false alarms per 1,000 on hotspot-free sites |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (k, how), r in V.items():
        e = r["dino"]
        L.append(f"| {k} | {FAM_NAME[k]} | {'–' if k == 'A0' else how} | {e['AP']:.3f} | {r['macro']:.3f} | {e['AP_G01']:.3f} | {e['AP_G02']:.3f} | {e['AP_G03']:.3f} | {e['AP_G04']:.3f} | "
                 f"{e['F1_best']:.3f} | {e['FPk_free_R80']:.1f} |")
    L += ["", "## F. Four-score mean with the DINOv3 branch replaced [held-out, 12 sites]", "",
          "| variant | averaging | AP | AP difference to A0 with 95% interval (images resampled) | best F1 (upper bound) | transferred F1 (cross-fold) | hotspots found / false alarms / missed | "
          "against A0: hotspots gained / lost, false alarms gained / lost | false alarms per 1,000 on hotspot-free sites | screening sites: AP / transferred F1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (k, how), r in V.items():
        e = r["ens"]
        bd = np.array([avg_prec(Y[d], r["s4"][d]) for d in draws]) - b0
        g_tp, l_tp = int((r["pred"] & ~base["pred"] & Y).sum()), int((~r["pred"] & base["pred"] & Y).sum())
        g_fp, l_fp = int((r["pred"] & ~base["pred"] & ~Y).sum()), int((~r["pred"] & base["pred"] & ~Y).sum())
        res["variants"][f"{k} {how}"] = dict(dino_AP=r["dino"]["AP"], dino_macro=r["macro"], ens_AP=e["AP"], ens_F1_best=e["F1_best"], f1t=r["f1t"], tp=r["tp"], fp=r["fp"], fn=r["fn"],
                                              d_ap=float(e["AP"] - base["ens"]["AP"]), d_ap_lo=float(np.quantile(bd, 0.025)), d_ap_hi=float(np.quantile(bd, 0.975)),
                                              gain_tp=g_tp, lost_tp=l_tp, gain_fp=g_fp, lost_fp=l_fp, fa_free=e["FPk_free_R80"], scr_ens_ap=r["scr_ens_ap"], scr_f1t=r["scr_f1t"])
        L.append(f"| {k} | {'–' if k == 'A0' else how} | {e['AP']:.4f} | {e['AP'] - base['ens']['AP']:+.4f} ({np.quantile(bd, 0.025):+.4f} to {np.quantile(bd, 0.975):+.4f}) | {e['F1_best']:.3f} | {r['f1t']:.3f} | "
                 f"{r['tp']} / {r['fp']} / {r['fn']} | +{g_tp} / -{l_tp}, +{g_fp} / -{l_fp} | {e['FPk_free_R80']:.1f} | {r['scr_ens_ap']:.4f} / {r['scr_f1t']:.3f} |")
    ok = [(kh, r) for kh, r in V.items() if kh[0] != "A0" and r["ens"]["AP"] >= base["ens"]["AP"] and r["f1t"] >= base["f1t"]]
    cand = max(ok, key=lambda t: t[1]["ens"]["AP"])[0] if ok else None
    L += ["", f"Averaging chosen by the declared rule: **{how8}**. Families that lose nothing on the screening sites: {', '.join(passed) if passed else 'none'}"
          + (f" -> A8 = stored crop + {', '.join(sum((FAM[k] for k in passed), []))}." if passed else "."),
          f"Variants that lose neither AP nor transferred F1 on the 12 sites: {', '.join(f'{k} ({h})' for (k, h), _ in ok) if ok else 'none'}. "
          f"Candidate by the declared rule: **{cand[0] + ' (' + cand[1] + ')' if cand else 'none'}**.", ""]
    res.update(how8=how8, passed=passed, candidate=list(cand) if cand else None, a8_views=sum((FAM[k] for k in passed), []))
    open(os.path.join(OUT, "label.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(OUT, "label.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "gt_variants.npz"), **{f"{k}_{h}": r["d"].astype(np.float32) for (k, h), r in V.items()})
    print("\n".join(L))


def stage_combo():
    """Post hoc (exploratory): the declared rule formed no A8 because no family kept the transferred F1 on the three screening sites.
    The three geometric families each raised the four-score AP on 12 sites, so they are combined here. Selected after seeing results."""
    D = load()
    Y, G, IMG = D["y"], D["g"], D["img"]
    s = sb.scores()
    R, J, E4 = s["R"], s["J"], s["E4"]
    Lg = dict(np.load(os.path.join(OUT, "gt_scores.npz")))
    Lg = {k: v.astype(np.float64) for k, v in Lg.items()}
    rows_of = collections.defaultdict(list)
    for i, k in enumerate(IMG):
        rows_of[k].append(i)
    rows_of = [np.array(v) for v in rows_of.values()]
    rs = np.random.RandomState(0)
    draws = [np.concatenate([rows_of[j] for j in rs.randint(0, len(rows_of), len(rows_of))]) for _ in range(400)]
    base4 = (R + sig(Lg["t0"]) + J + E4) / 4
    bpred = transferred(Y, G, base4)[4]
    b0 = np.array([avg_prec(Y[d], base4[d]) for d in draws])
    L = ["# Plan 16: combinations of the geometric views [training data, every site held out] - POST HOC, exploratory", "",
         "Made after the declared results were seen: the declared rule formed no A8, and the three geometric families each raised the four-score AP on the 12 sites.", "",
         "| variant | views | averaging | DINOv3 alone: pooled AP / macro AP / false alarms per 1,000 on hotspot-free sites | four-score mean: AP | difference to A0 with 95% interval | best F1 (upper bound) | "
         "transferred F1 | found / false alarms / missed | against A0: hotspots +/-, false alarms +/- | false alarms per 1,000 on hotspot-free sites | G01 / G02 / G03 / G04 (four-score AP) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = dict(np.load(os.path.join(OUT, "gt_variants.npz")))
    res = {}
    for k, vs in [("A0", [])] + list(POST.items()):
        for how in (("logit",) if k == "A0" else ("prob", "logit")):
            d = agg(Lg, vs, how)
            s4 = (R + d + J + E4) / 4
            e, e4 = evaluate(d), evaluate(s4)
            f1t, tp, fp, fn, pred = transferred(Y, G, s4)
            bd = np.array([avg_prec(Y[q], s4[q]) for q in draws]) - b0
            out[f"{k}_{how}"] = d.astype(np.float32)
            res[f"{k} {how}"] = dict(dino_AP=e["AP"], ens_AP=e4["AP"], ens_F1_best=e4["F1_best"], f1t=f1t, tp=tp, fp=fp, fn=fn, d_ap_lo=float(np.quantile(bd, .025)), d_ap_hi=float(np.quantile(bd, .975)))
            L.append(f"| {k} | {POST_NAME.get(k, 'stored crop only')} | {'–' if k == 'A0' else how} | {e['AP']:.3f} / {np.mean([e[f'AP_G0{i}'] for i in (1, 2, 3, 4)]):.3f} / {e['FPk_free_R80']:.1f} | {e4['AP']:.4f} | "
                     f"{e4['AP'] - evaluate(base4)['AP']:+.4f} ({np.quantile(bd, .025):+.4f} to {np.quantile(bd, .975):+.4f}) | {e4['F1_best']:.3f} | {f1t:.3f} | {tp} / {fp} / {fn} | "
                     f"+{int((pred & ~bpred & Y).sum())} / -{int((~pred & bpred & Y).sum())}, +{int((pred & ~bpred & ~Y).sum())} / -{int((~pred & bpred & ~Y).sum())} | {e4['FPk_free_R80']:.1f} | "
                     + " / ".join(f"{e4[f'AP_G0{i}']:.3f}" for i in (1, 2, 3, 4)) + " |")
    np.savez_compressed(os.path.join(OUT, "gt_variants.npz"), **out)
    json.dump(res, open(os.path.join(OUT, "label_posthoc.json"), "w"), indent=1)
    open(os.path.join(OUT, "label_posthoc.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def stage_test(variant, how, ver, name, match_fc=False):
    D = load()
    Y = D["y"]
    s = sb.scores()
    lab = json.load(open(os.path.join(OUT, "label.json")))
    views = lab["a8_views"] if variant == "A8" else POST[variant] if variant in POST else FAM[variant]
    Dg, Di = dload("IR_gt"), dload("IR_gt_iron")
    P = fit_params(np.concatenate([Dg, Di]), np.concatenate([Y, Y]))                     # the all-sites layer of dino_cls.py --predict
    Lt = {v: logit(P, feat("test", v)) for v in ["t0"] + views}
    d0 = float(np.abs(sig(Lt["t0"]) - s["d"]).max())
    dt = agg(Lt, views, how)
    d_oof = np.load(os.path.join(OUT, "gt_variants.npz"))[f"{variant}_{how}"].astype(np.float64)
    colour, is_hs, is_panel, img = s["colour"], s["is_hs"], s["is_panel"], s["img"]
    m16, t3, t4, te4 = sb.v16_mark()
    m, a3, a4, x4 = sb.rule_marks(s["R"], d_oof, s["J"], s["E4"], s["r"], dt, s["j"], s["e4"], colour)
    if match_fc:                                                                     # same number of false-colour panels as v16, ranked by the new four-score mean
        fc = is_panel & colour
        idx = np.nonzero(fc)[0]
        m = m.copy()
        m[fc] = False
        m[idx[np.argsort(-x4[idx], kind="stable")[:int((m16 & fc).sum())]]] = True
    hot16, hot = is_hs | (is_panel & m16), is_hs | (is_panel & m)
    # repeated gray panels (check only)
    pos = {(d["key"], d["idx"]): j for j, d in enumerate(s["dom"])}
    T = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(ROOT, "outputs/test_clusters/consistency_tracks.csv"))):
        if r["false_colour"] == "0":
            T[r["track"]].append(pos[(r["image"].replace("\\\\", "/"), int(r["idx"]))])
    from emb_io import meta
    box = np.array([q["box"] for q in meta("IR_test")], np.float32)
    aspect = (box[:, 2] - box[:, 0]) / np.maximum(box[:, 3] - box[:, 1], 1)
    tracks = [np.array(r) for r in T.values()]
    tracks = [r for r in tracks if len(set(img[r])) == len(r) and aspect[r].max() / aspect[r].min() <= 1.5 and np.ptp(te4[r]) <= 0.4]

    def rep(sc, thr):
        rg = np.array([np.ptp(sc[r]) for r in tracks])
        within = sum(((sc[r] - sc[r].mean()) ** 2).sum() for r in tracks)
        allv = np.concatenate([sc[r] for r in tracks])
        band = {}
        for nm, lo, hi in (("low", -1, 0.1), ("borderline", 0.1, 0.5), ("high", 0.5, 2)):
            k = [i for i, r in enumerate(tracks) if lo <= s["d"][r].mean() < hi]
            band[nm] = (len(k), float(np.median(rg[k])) if k else 0.0)
        return dict(med=float(np.median(rg)), p90=float(np.quantile(rg, 0.9)), share=float(within / ((allv - allv.mean()) ** 2).sum()),
                    cross=int(sum((sc[r] >= thr).any() and (sc[r] < thr).any() for r in tracks)), band=band)
    L = [f"# Plan 16: test diagnostic of the fixed candidate {variant} ({how} averaging; views: stored crop + {', '.join(views)}) [test, no labels]", "",
         f"**T0 on test.** The all-sites layer refitted with the original recipe gives probabilities that differ from the stored test scores by at most {d0:.6f}.", "",
         f"Rule as v16 with the DINOv3 score replaced: thresholds from the held-out train scores {a3:.3f} / {a4:.3f} (v16: {t3:.3f} / {t4:.3f}); "
         + ("false colour: the same NUMBER of panels as v16, ranked by the new four-score mean (the 0.18 of v16 was tuned for the old score scale)." if match_fc else "false colour 0.18.")
         + f" Panels with a four-score mean >= 0.18: v16 gray {int((te4[~colour] >= .18).sum())} / false colour {int((te4[colour] >= .18).sum())}; "
         f"candidate {int((x4[~colour] >= .18).sum())} / {int((x4[colour] >= .18).sum())}.", "",
         "| | v16 | candidate |", "|---|---|---|",
         f"| DINOv3 score >= 0.5: gray / false colour | {int((s['d'][~colour] >= .5).sum()):,} / {int((s['d'][colour] >= .5).sum()):,} | {int((dt[~colour] >= .5).sum()):,} / {int((dt[colour] >= .5).sum()):,} |",
         f"| median DINOv3 score: gray / false colour | {np.median(s['d'][~colour]):.4f} / {np.median(s['d'][colour]):.4f} | {np.median(dt[~colour]):.4f} / {np.median(dt[colour]):.4f} |",
         f"| hotspots: gray / false colour | {int((hot16 & ~colour).sum())} / {int((hot16 & colour).sum())} | {int((hot & ~colour).sum())} / {int((hot & colour).sum())} |",
         f"| added against v16: gray / false colour | | {int((hot & ~hot16 & ~colour).sum())} / {int((hot & ~hot16 & colour).sum())} |",
         f"| removed against v16: gray / false colour | | {int((hot16 & ~hot & ~colour).sum())} / {int((hot16 & ~hot & colour).sum())} |",
         f"| most hotspots in one image | {int(np.bincount(img[hot16]).max())} | {int(np.bincount(img[hot]).max())} |", "",
         f"## Repeated gray panels ({len(tracks):,}; a check, not used by the method)", "",
         "| score | range between copies: median / 90% | share of the variation that is between copies | panels with copies on both sides of the line | "
         "median range for panels whose stored DINOv3 score is low (< 0.1) / borderline (0.1 to 0.5) / high (>= 0.5) |", "|---|---|---|---|---|"]
    for nm, sc, thr in (("DINOv3, stored crop (line 0.18)", s["d"], 0.18), ("DINOv3, averaged views (line 0.18)", dt, 0.18), ("four-score mean, v16 (line 0.18)", te4, 0.18),
                        ("four-score mean, candidate (line 0.18)", x4, 0.18)):
        r = rep(sc, thr)
        L.append(f"| {nm} | {r['med']:.3f} / {r['p90']:.3f} | {r['share']:.0%} | {r['cross']} | " + " / ".join(f"{r['band'][b][1]:.3f} (n = {r['band'][b][0]})" for b in ("low", "borderline", "high")) + " |")
    mix = lambda h: sum(0 < h[r].sum() < len(r) for r in tracks)
    L += ["", f"Repeated panels with mixed final decisions: v16 {mix(hot16)}, candidate {mix(hot)}.", ""]
    sub = sb.build(hot & is_panel)
    n = sb.counts(sub)
    dst = sb.write(sub, name, os.path.join(ROOT, "outputs", ver))
    L += [f"File: `{os.path.basename(dst)}` — {sum(n.values()):,} objects (panel {n['solar_panel']:,} / hotspot {n['hotspot']:,} / crack {n['crack']}).", ""]
    open(os.path.join(OUT, f"test_{variant}_{how}{'_fcmatched' if match_fc else ''}.md"), "w").write("\n".join(L) + "\n")
    np.savez_compressed(os.path.join(OUT, f"test_scores_{variant}_{how}.npz"), dino_tta=dt.astype(np.float32), **{"logit_" + v: Lt[v].astype(np.float32) for v in Lt})
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="label")
    ap.add_argument("--variant", default="A1"), ap.add_argument("--agg", default="logit")
    ap.add_argument("--ver", default="v28"), ap.add_argument("--name", default=None)
    ap.add_argument("--match-fc", action="store_true", help="mark the same number of false-colour panels as v16 (ranking test, no threshold effect)")
    a = ap.parse_args()
    if a.stage == "label":
        stage_label()
    elif a.stage == "combo":
        stage_combo()
    else:
        stage_test(a.variant, a.agg, a.ver, a.name or f"20261130_{a.ver}_v16-dino-tta-{a.variant}-{a.agg}{'-fc-count-matched' if a.match_fc else ''}.json", a.match_fc)
