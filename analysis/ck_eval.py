"""Crack bench: every score with one site held out, at test scale, and the same scores on the test boxes.

Scores (probability of 'crack' per EO module):
  R        ResNet-18 crop classifier (analysis/ck_resnet.py), seeds averaged     Rf   the same, mean over the four flips
  Rnb      ResNet with the neighbours' median crop as extra input (ck_resnet2)   Rts  ResNet trained at test scale (ck_resnet2)
  D        frozen DINOv3 [CLS, mean patch] + linear layer (dino_cls.fit recipe: trained on the stored crops and their down-scaled copies)
  Dnb      the same with "feature minus the mean feature of the other modules of the image" appended (the configuration used so far)
  ..tta    mean logit over 10 views of the crop (stored, 3 flips, box moved in 4 directions, grown, shrunk; analysis/ck_feats.py)
  means    mean of probabilities of the listed scores
Labelled numbers [training data, every site held out, crops at TEST SCALE]: AP on the three sites with cracks (G01 34, G04 310, G07 8),
cracks found at 0.5, and normal modules at 0.5 or more on the nine crack-free sites (false alarms). 29,905 modules, 352 cracks.
Test [no labels]: modules at 0.5 / 0.75 or more; how many of the 25 frames of the repeated cracked module (track of ck_tracks.py with
20 crack decisions in v16; the leaderboard result cannot be explained unless this module is a labelled crack) reach 0.5.
Outputs: outputs/crack_bench/eval.md, oof.npz, test.npz
Usage (repo root, env AICUP): python analysis/ck_eval.py
"""
import glob, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crack_cls as C
from ck_feats import VIEWS
from ck_resnet import OUT, ROOT, rows_of
from dino_cls import with_nb
from tta_eval import fit_params, logit, sig

feat = lambda s, v: np.load(os.path.join(OUT, "feat", s, v + ".npy")).astype(np.float32)


def resnet_oof(variant, n):
    d = os.path.join(OUT, "resnet" + ("" if variant == "base" else "_" + variant))
    out = {}
    for key in ("native", "ts", "ts_flip"):
        S = []
        for s in range(10):
            fs = sorted(glob.glob(os.path.join(d, f"G*_s{s}.npz")))
            if len(fs) < 12:
                continue
            a = np.full(n, np.nan)
            for f in fs:
                z = np.load(f)
                a[z["idx"]] = z[key]
            S.append(a)
        if S:
            out[key] = np.mean(S, 0)
            out["seeds"] = len(S)
            out[key + "_each"] = S
    return out


def resnet_test(variant):
    d = os.path.join(OUT, "resnet" + ("" if variant == "base" else "_" + variant))
    fs = sorted(glob.glob(os.path.join(d, "test_s*.npz")))
    return (np.mean([np.load(f)["p"] for f in fs], 0), np.mean([np.load(f)["p_flip"] for f in fs], 0), len(fs)) if fs else None


def main():
    tr, te = rows_of("train"), rows_of("test")
    Y = np.array([r["label"] == "crack" for r in tr])
    G = np.array([r["group"] for r in tr])
    sites = sorted(set(G))
    free = ~np.isin(G, ["G01", "G04", "G07"])
    oof, tst, note = {}, {}, []
    for v, name in (("base", "R"), ("nb", "Rnb"), ("ts", "Rts")):
        o, t = resnet_oof(v, len(tr)), resnet_test(v)
        if "ts" in o and t is not None:
            oof[name], oof[name + "f"], oof[name + " native"] = o["ts"], o["ts_flip"], o["native"]
            tst[name], tst[name + "f"] = t[0], t[1]
            tst[name + " native"] = t[0]
            note.append(f"{name}: {o['seeds']} seeds held out, {t[2]} seeds on test")
            if name == "R":
                oof["R one seed"], tst["R one seed"] = o["ts_each"][0], np.load(os.path.join(OUT, "resnet/test_s0.npz"))["p"]
    # DINOv3
    have_ts = all(os.path.exists(os.path.join(OUT, "feat/train_ts", v + ".npy")) for v in VIEWS)
    have_te = all(os.path.exists(os.path.join(OUT, "feat/test", v + ".npy")) for v in VIEWS)
    if have_ts and have_te:
        Fn = feat("train_native", "n0")
        Fs = np.load(os.path.join(ROOT, "outputs/dino/EO_train_small.npz"))["feat"].astype(np.float32)
        Fts = {v: feat("train_ts", v) for v in VIEWS}
        Fte = {v: feat("test", v) for v in VIEWS}
        for cfg, name in (("f", "D"), ("nb", "Dnb")):
            X = (lambda F, m: with_nb(F, m)) if cfg == "nb" else (lambda F, m: F)
            Xn, Xs = X(Fn, tr), X(Fs, tr)
            Lg = {v: np.zeros(len(tr)) for v in VIEWS}
            for s in sites:
                a, b = G != s, G == s
                P = fit_params(np.concatenate([Xn[a], Xs[a]]), np.concatenate([Y[a], Y[a]]))
                for v in VIEWS:
                    Lg[v][b] = logit(P, X(Fts[v], tr)[b])
            oof[name], oof[name + " tta"] = sig(Lg["n0"]), sig(np.mean([Lg[v] for v in VIEWS], 0))
            P = fit_params(np.concatenate([Xn, Xs]), np.concatenate([Y, Y]))
            Lt = {v: logit(P, X(Fte[v], te)) for v in VIEWS}
            tst[name], tst[name + " tta"] = sig(Lt["n0"]), sig(np.mean([Lt[v] for v in VIEWS], 0))
            del Xn, Xs
            torch.cuda.empty_cache()
        ref = {(r["stem"], r["idx"]): r["score"] for r in json.load(open(os.path.join(ROOT, "outputs/dino/EO_test_scores.json")))}
        note.append(f"DINOv3 'Dnb' on the stored test crops against the stored test scores: largest difference {max(abs(tst['Dnb'][i] - ref[(r['stem'], r['idx'])]) for i, r in enumerate(te)):.6f}")
    else:
        note.append("DINOv3 view features not finished: DINOv3 rows missing")
    mean = lambda d, ks: np.mean([d[k] for k in ks], 0)
    combos = {"mean(Rf, Rnbf, Rtsf)": ["Rf", "Rnbf", "Rtsf"], "mean(R, Dnb)": ["R", "Dnb"], "mean(Rf, Dnb tta)": ["Rf", "Dnb tta"], "mean(Rf, D tta)": ["Rf", "D tta"],
              "mean(Rf, Rnbf, Rtsf, Dnb tta)": ["Rf", "Rnbf", "Rtsf", "Dnb tta"], "mean(Rf, Rnbf, Dnb tta)": ["Rf", "Rnbf", "Dnb tta"], "mean(Rf, Rnbf)": ["Rf", "Rnbf"],
              "mean(Rf, Rnbf, D tta, Dnb tta)": ["Rf", "Rnbf", "D tta", "Dnb tta"]}
    for name, ks in combos.items():
        if all(k in oof for k in ks):
            oof[name], tst[name] = mean(oof, ks), mean(tst, ks)
    z = np.load(os.path.join(OUT, "tracks.npz"))
    track, crack = z["track"], z["crack"]
    big = max(np.unique(track[crack & (track >= 0)]), key=lambda t: crack[track == t].sum())
    bigm = track == big
    blob = crack & np.array([int(r["n_modules"]) <= 12 for r in te])                   # the dark close-up crack decisions of v16
    L = ["# Crack bench: scores with one site held out (test scale), and on the test boxes", "", "; ".join(note) + ".", "",
         "## Labelled [training data, every site held out, crops at test scale unless 'native']", "",
         "| score | AP G01 (34 cracks) | AP G04 (310) | AP G07 (8) | pooled AP (12 sites) | cracks at 0.5 or more: G01 / G04 / G07 | normal modules at 0.5 or more on the crack sites | on the 9 crack-free sites (of "
         + f"{int(free.sum()):,}) | best F1 (upper bound) |", "|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for k, s in oof.items():
        m = {g: C.metrics(Y[G == g], s[G == g]) for g in ("G01", "G04", "G07")}
        pooled = C.metrics(Y, s)
        hit = [int((s[Y & (G == g)] >= .5).sum()) for g in ("G01", "G04", "G07")]
        r = dict(ap={g: float(m[g]["ap"]) for g in m}, pooled=float(pooled["ap"]), f1=float(pooled["f1"]), hit=hit, fa_crack_sites=int((s[~Y & ~free] >= .5).sum()), fa_free=int((s[free] >= .5).sum()))
        res[k] = r
        L.append(f"| {k} | {r['ap']['G01']:.3f} | {r['ap']['G04']:.3f} | {r['ap']['G07']:.3f} | {r['pooled']:.3f} | {hit[0]} / {hit[1]} / {hit[2]} | {r['fa_crack_sites']} | {r['fa_free']} | {r['f1']:.3f} |")
    L += ["", f"## Test boxes [no labels]: {len(te):,} modules, v16 marks {int(crack.sum())} cracks", "",
          f"'Repeated module' = the {int(bigm.sum())} frames of one physical module (20 of them are crack decisions in v16). 'Dark close-ups' = the {int(blob.sum())} crack decisions of v16 in close-up images.", "",
          "| score | modules at 0.5 or more | at 0.75 or more | of the 47 crack decisions of v16 at 0.5 or more | repeated module: frames at 0.5 or more (of " + f"{int(bigm.sum())}) | its lowest / median score | "
          "dark close-ups at 0.5 or more (of " + f"{int(blob.sum())}) | modules at 0.5 or more that v16 does not mark |", "|---|---|---|---|---|---|---|---|"]
    for k, s in tst.items():
        r = dict(ge05=int((s >= .5).sum()), ge075=int((s >= .75).sum()), v16=int((s[crack] >= .5).sum()), big=int((s[bigm] >= .5).sum()), blob=int((s[blob] >= .5).sum()), new=int((s[~crack] >= .5).sum()))
        res["test " + k] = r
        L.append(f"| {k} | {r['ge05']} | {r['ge075']} | {r['v16']} | {r['big']} | {s[bigm].min():.2f} / {np.median(s[bigm]):.2f} | {r['blob']} | {r['new']} |")
    L.append("")
    open(os.path.join(OUT, "eval.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(OUT, "eval.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "oof.npz"), **{k.replace("/", "_"): v.astype(np.float32) for k, v in oof.items()})
    np.savez_compressed(os.path.join(OUT, "test.npz"), **{k.replace("/", "_"): v.astype(np.float32) for k, v in tst.items()})
    print("\n".join(L))


if __name__ == "__main__":
    main()
