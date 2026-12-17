"""Plan 22, step 6: multi-view averaging (analysis/mv_hotspot.py, v47) for a chain folder with the new outlines.

The same physical module is photographed in several thermal frames; its four-score mean is averaged over the frames that show it.
  --stage train   [training data, labels, every site held out] the view-averaged four-score mean on today's base (v56 scores, then
                  the v57 reflection check; with --reflect: the scores of the reflection module from outputs/reflect/eval_scores.npz).
                  Links: outputs/plan20_multiview/links_train.npz (training boxes did not change).
  --stage links   [test, no labels] links between the false-colour thermal rows of the chain folder: the registered EO frame pairs of
                  plan 20 (outputs/plan20_multiview/pairs_test.npz, independent of any box) + this folder's rows, EO rows and
                  thermal-to-EO mapping (eo_of.npy) -> <out>/mv_links.npz. Gray test shots are not linked (no registered pairs).
views(out) is used by analysis/nb_build.py --mv: false-colour modules are ranked by the view-averaged mean, same number of marks.
Usage (repo root, env AICUP): python analysis/mv_nb.py --stage train [--reflect B C 0.5] | --stage links --out outputs/nb2
"""
import argparse, collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P20 = os.path.join(ROOT, "outputs/plan20_multiview")


def train_views():
    z = np.load(os.path.join(P20, "links_train.npz"))
    v = {}
    for i, j in zip(z["i"], z["j"]):
        v.setdefault(int(i), set()).add(int(j))
    return v


def stage_links(out):
    import ck_register as R
    import hs_domain as hd
    import mv_hotspot as MVH
    import nb_feats as NF
    rows, erows = NF.load_rows(out)
    _, _, meta = NF.load_set(out)
    dead = np.array([r["dup"] or m.get("nocrop", False) for r, m in zip(rows, meta)])
    _, stems, _, _, _, _ = R.setup("test")                                              # the image order the registered pairs refer to
    sidx = {s: i for i, s in enumerate(stems)}
    ebox = np.array([r["box"] for r in erows], np.float32)
    live = collections.defaultdict(list)
    for i, r in enumerate(erows):
        if not r["dup"]:
            live[sidx[os.path.basename(r["key"])[:-4]]].append(i)
    rof = collections.defaultdict(lambda: np.zeros(0, int), {k: np.array(v) for k, v in live.items()})
    rows_of_shot = collections.defaultdict(list)
    for k, r in enumerate(rows):
        if r["colour"] and not dead[k]:
            rows_of_shot[sidx[os.path.basename(r["key"])[:-4]]].append(k)
    eo_of = np.load(os.path.join(out, "eo_of.npy"))
    F = np.load(os.path.join(out, "feat_test.npz"))["orig"]
    lv = np.nonzero(~dead)[0]
    Xz, names = hd.add_z(F[lv], [meta[i] for i in lv])
    gap = np.zeros(len(rows))
    gap[lv] = Xz[:, names.index("gap_z")]
    z = np.load(os.path.join(P20, "pairs_test.npz"))
    views, st = MVH.link(z["a"], z["b"], z["H"], rows_of_shot, eo_of, ebox, rof, gap)
    np.savez_compressed(os.path.join(out, "mv_links.npz"), i=np.array([i for i, v in views.items() for j in v]), j=np.array([j for i, v in views.items() for j in v]))
    nfc = sum(len(v) for v in rows_of_shot.values())
    old = np.load(os.path.join(P20, "links_test.npz"))
    msg = (f"false-colour shots {len(rows_of_shot)}, registered EO frame pairs {len(z['a']):,}, pairs with at least 15 linked modules {st['pairs']:,} (median rank correlation of the hot-spot measure "
           f"{st['cor_median']:.2f}), kept {st['kept']:,}; modules seen in at least one other frame {len(views):,} of {nfc:,} ({len(views) / max(nfc, 1):.0%}); "
           f"on our old boxes (plan 20): {len(set(old['i'].tolist())):,}")
    json.dump(dict(st, modules_with_views=len(views), false_colour_modules=nfc, text=msg), open(os.path.join(out, "mv_links.json"), "w"), indent=1)
    print(msg, flush=True)


def views(out):
    z = np.load(os.path.join(out, "mv_links.npz"))
    v = {}
    for i, j in zip(z["i"], z["j"]):
        v.setdefault(int(i), set()).add(int(j))
    return v


def stage_train(reflect):
    import mv_hotspot as MVH
    import nb_build as NBD
    import tta_eval as E
    from dr_bench import ap as AP
    T = NBD.train_side()
    St, Y = T["St"], T["Y"]
    D, s = St["D"], St["s"]
    G, IMG = D["g"], D["img"]
    V = train_views()
    box_cap = np.load(os.path.join(ROOT, "outputs/eo_hint/glare2_train.npz"))["box_cap"]
    x56 = (St["R3"] + St["Dt"] + T["JB"] + s["E4"]) / 4
    cases = [("v57: every frame on its own", x56, box_cap >= 0.2, False), ("v57 scores averaged over the views of the same module", x56, box_cap >= 0.2, True)]
    if reflect:
        ES = np.load(os.path.join(ROOT, "outputs/reflect/eval_scores.npz"))
        xr = ES[f"x0_{reflect[0]}{reflect[1]}"]
        g = (ES["share"] >= float(reflect[2])) if float(reflect[2]) else np.zeros(len(Y), bool)
        nm = f"reflection module (arm {reflect[0]}, E4 of arm {reflect[1]}, guard {float(reflect[2]):.0%})"
        cases += [(nm + ": every frame on its own", xr, g, False), (nm + ", averaged over the views", xr, g, True)]
    rs = np.random.RandomState(0)
    rows_img = [np.nonzero(IMG == i)[0] for i in range(IMG.max() + 1)]
    boots = [np.concatenate([rows_img[i] for i in rs.randint(0, len(rows_img), len(rows_img))]) for _ in range(500)]
    ref = np.where(cases[0][2], 0.0, x56)
    has = np.zeros(len(Y), bool)
    has[list(V)] = True
    L = ["# Multi-view averaging on today's base [training data, labels, every site held out]", "",
         f"Modules with at least one other view: {int(has.sum()):,} of {len(Y):,} ({int((has & Y).sum())} of {int(Y.sum())} hotspots). The reflection check / guard is applied after the averaging.", "",
         "| scores | AP (four-score mean) | change against v57 | 90% interval | F1 | found / missed | false alarms | false alarms G09 / G10 / G11 / G12 |", "|---|---|---|---|---|---|---|---|"]
    res = []
    for name, x0, g, mv in cases:
        xa = MVH.averaged(x0, V) if mv else x0
        p = E.transferred(Y, G, xa)[4] & ~g
        x = np.where(g, 0.0, xa)
        tp, fp, fn = int((p & Y).sum()), int((p & ~Y).sum()), int((~p & Y).sum())
        d = np.array([AP(Y[ix], x[ix]) - AP(Y[ix], ref[ix]) for ix in boots])
        res.append(dict(name=name, ap=AP(Y, x), lo=float(np.quantile(d, .05)), hi=float(np.quantile(d, .95)), tp=tp, fp=fp, fn=fn))
        L.append(f"| {name} | {AP(Y, x):.4f} | {AP(Y, x) - AP(Y, ref):+.4f} | {np.quantile(d, .05):+.4f} .. {np.quantile(d, .95):+.4f} | {2 * tp / (2 * tp + fp + fn):.3f} | {tp} / {fn} | {fp} | "
                 + " / ".join(str(int((p & ~Y & (G == g_)).sum())) for g_ in ("G09", "G10", "G11", "G12")) + " |")
    os.makedirs(os.path.join(ROOT, "outputs/reflect"), exist_ok=True)
    open(os.path.join(ROOT, "outputs/reflect/mv_train.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(ROOT, "outputs/reflect/mv_train.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "links"], required=True)
    ap.add_argument("--out", default="outputs/nb2")
    ap.add_argument("--reflect", nargs=3, default=None)
    a = ap.parse_args()
    if a.stage == "train":
        stage_train(a.reflect)
    else:
        stage_links(os.path.join(ROOT, a.out))
