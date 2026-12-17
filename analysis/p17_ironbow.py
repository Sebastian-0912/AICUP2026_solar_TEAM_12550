"""plan/17 phases 0 and 1: is Ironbow colour a better input than gray for the frozen DINOv3 hotspot branch?

Four versions of every official training IR image, same boxes, the transformation applied to the whole image before cropping:
  I0  gray          the image as it is
  I1  Ironbow       P(x): gray value -> colour of FLIR's published Ironbow palette (ramp of cache/ironbow_ramp.npy, the
                    same ramp analysis/ironbow.py uses), saved as JPEG quality 95 without chroma subsampling (the settings of the
                    organisers' files, read from the headers of the training images) and read again
  I2  BT.601        G(P(x)): luminance of the Ironbow JPEG = what today's pipeline does with a false-colour test image
  I3  inverse       Q(P(x)): luminance put through the inverse Ironbow table of analysis/ironbow.py
Pixels that are masked in the original (gray value <= 8) keep their original value in every version; valid pixels stay valid (>= 9).
  --stage prep   phase 0: palette, round-trip error on all training images, crops of I1..I3 (and a check that I0 gives the stored crops)
  --stage feat   DINOv3 features [CLS, mean patch token] of the new crops; and of the false-colour TEST boxes cut from the original
                 colour image (no label, nothing fitted on them)
  --stage eval   phase 1: linear layers (recipe of the deployed branch: analysis/tta_eval.fit_params) trained on one version of the other
                 11 sites and scored on all four versions of the held-out site; diagnostics; four-score mean; check on real false colour
Linear layers: Gray (I0), Ironbow (I1), BT.601 (I2), Inverse (I3), Mixed (I0 + I1, both views of every panel), and the DEPLOYED recipe
(I0 + the brightness-remapped gray copies of analysis/dino_feats.py), which must reproduce the stored held-out scores.

Declared before any result:
  control       = the deployed recipe scored on gray (the stored DINOv3 score of the four-score mean).
  candidates    = Ironbow layer on Ironbow input; Mixed layer on gray, on Ironbow, and the mean of its two logits; clean Gray on gray.
  'it works'    = a candidate, put in the place of the DINOv3 score in the four-score mean (ResNet + DINOv3 + hand-made J + E4) / 4,
                  raises the AP over the 12 held-out sites with an image-grouped bootstrap interval (90%) above 0 AND does not lose
                  transferred F1 (threshold of a site = best threshold of the other 11). Only then are phases 2 - 5 run.
  A gain on synthetic Ironbow alone, or of DINOv3 alone, does not count (plan gates B and E).
Outputs: outputs/ironbow_plan17/ crops_I*.npy, feat_*.npy, ironbow_preprocessing_audit.md, ironbow_representation_matrix.csv,
         ironbow_diagnostics.md, ironbow_ensemble_report.md, eval.json
Usage (repo root, env AICUP): python analysis/p17_ironbow.py --stage prep | feat | eval
"""
import argparse, csv, io, json, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ironbow as IB
from tta_views import recrop

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/ironbow_plan17")
REPS = ["I0", "I1", "I2", "I3"]
RNAME = {"I0": "gray", "I1": "Ironbow", "I2": "BT.601 of Ironbow", "I3": "inverse table"}
CFG = {"Gray": ["I0"], "Ironbow": ["I1"], "BT.601": ["I2"], "Inverse": ["I3"], "Mixed": ["I0", "I1"], "Deployed": ["I0", "remap"]}
_P = {}


def palette():
    """-> pal (256, 3) BGR uint8: colour of display intensity 0..255; inv (256,) luminance -> display intensity"""
    if not _P:
        ramp = np.load(os.path.join(ROOT, "cache/ironbow_ramp.npy"))[::-1]              # cold -> hot, as analysis/ironbow.build_lut
        I = np.linspace(0, 255, len(ramp))
        _P["pal"] = np.clip(np.rint(np.stack([np.interp(np.arange(256), I, ramp[:, c]) for c in range(3)], 1)), 0, 255).astype(np.uint8)
        _P["inv"], _P["fwd"], _P["info"] = IB.lut()
    return _P["pal"], _P["inv"]


def jpeg(bgr, q=95):
    """JPEG as the organisers' files: quality 95, no chroma subsampling"""
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(b, "JPEG", quality=q, subsampling=0)
    return cv2.imdecode(np.frombuffer(b.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def versions(g, with_stats=False):
    """g: gray image uint8 -> dict I1 (BGR), I2, I3 (gray), and optionally the round-trip statistics on the valid pixels"""
    pal, inv = palette()
    valid = g > 8
    iron = cv2.merge([g, g, g])
    iron[valid] = pal[g[valid]]
    dec = jpeg(iron)
    y = cv2.cvtColor(dec, cv2.COLOR_BGR2GRAY)
    i1 = dec.copy()
    i1[~valid] = g[~valid][:, None]

    def keep(a):
        o = g.copy()
        o[valid] = np.clip(np.rint(a[valid]), 9, 255).astype(np.uint8)
        return o
    out = {"I1": i1, "I2": keep(y.astype(np.float64)), "I3": keep(inv[y])}
    if with_stats:
        info = _P["info"]
        y0 = cv2.cvtColor(iron, cv2.COLOR_BGR2GRAY)
        gv = g[valid].astype(np.float64)
        st = {}
        for name, a in (("BT.601, no JPEG", y0.astype(np.float64)), ("straight line, no JPEG", np.clip(info["affine_a"] * y0 + info["affine_b"], 0, 255)), ("inverse table, no JPEG", inv[y0]),
                        ("BT.601, JPEG 95", y.astype(np.float64)), ("straight line, JPEG 95", np.clip(info["affine_a"] * y + info["affine_b"], 0, 255)), ("inverse table, JPEG 95", inv[y])):
            e = np.abs(np.rint(a[valid]) - gv).astype(np.int64)
            st[name] = np.bincount(e, minlength=256)
        st["n_valid"], st["n_masked"] = int(valid.sum()), int((~valid).sum())
        st["valid_dark"] = int((y[valid] <= 8).sum())                                   # valid pixels whose luminance would look masked
        st["masked_bright"] = int((y[~valid] > 8).sum())                                # masked pixels that JPEG lifts above the mask level
        st["inv_at_0"], st["inv_at_255"] = int((np.rint(inv[y][valid]) <= 0).sum()), int((np.rint(inv[y][valid]) >= 255).sum())
        return out, st
    return out


def _image(a):
    cv2.setNumThreads(1)
    path, boxes = a
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    v, st = versions(g, True)
    crops = {r: [] for r in REPS}
    for b in boxes:
        x0, y0, x1, y1 = [int(round(t)) for t in b]
        c0 = g[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
        rot = c0.shape[1] > c0.shape[0]
        crops["I0"].append(recrop(g, (x0, y0, x1, y1), rot))
        for r in REPS[1:]:
            crops[r].append(recrop(v[r], (x0, y0, x1, y1), rot))
    return crops, st


def stage_prep():
    from dr_bench import load
    os.makedirs(OUT, exist_ok=True)
    D = load()
    meta, stored = D["meta"], D["crop"]
    pal, inv = palette()
    by = {}
    for i, m in enumerate(meta):
        by.setdefault(m["stem"], []).append(i)
    stems = sorted(by)
    with Pool(16) as p:
        res = p.map(_image, [(os.path.join(ROOT, "data/train/IR/image", s + ".jpg"), [meta[i]["box"] for i in by[s]]) for s in stems], chunksize=8)
    C = {"I0": np.zeros_like(stored), "I1": np.zeros(stored.shape + (3,), np.uint8), "I2": np.zeros_like(stored), "I3": np.zeros_like(stored)}
    tot, small = {}, 0
    for s, (crops, st) in zip(stems, res):
        for k, i in enumerate(by[s]):
            for r in REPS:
                c = crops[r][k]
                if c is None:                                                           # box smaller than 3 pixels: stored crop in every version
                    c = stored[i] if r != "I1" else cv2.merge([stored[i]] * 3)
                    small += r == "I0"
                C[r][i] = c
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
    same = int((C["I0"].reshape(len(stored), -1) == stored.reshape(len(stored), -1)).all(1).sum())
    for r in REPS[1:]:
        np.save(os.path.join(OUT, f"crops_{r}.npy"), C[r])
    Yp = pal.astype(np.float64) @ IB.W601
    L = ["# Plan 17, phase 0: preprocessing audit [official training images only]", "",
         "## Palette", "",
         f"Source: FLIR's published sample image `e95_ironbow.jpg` (URL in plan/17), colour ramp at columns 622 – 632, rows 32 – 422, {_P['info']['n']} colours, cold to hot; the same ramp as "
         "`analysis/ironbow.py`. No competition pixel is used to build it.",
         f"Forward table P: 256 colours, one per gray value. Cold end (BGR) {pal[0].tolist()}, middle {pal[128].tolist()}, hot end {pal[255].tolist()}. "
         f"Luminance along the palette: {Yp.min():.1f} to {Yp.max():.1f}; it falls between neighbouring gray values in {int((np.diff(Yp) < 0).sum())} of 255 steps "
         f"(largest drop {max(0.0, float(-np.diff(Yp).min())):.2f}).",
         "Channel order: OpenCV BGR throughout; converted to RGB only at the DINOv3 input. Direction: P maps gray to colour, Q = inverse table applied to the BT.601 luminance.", "",
         "## File format", "",
         "The organisers' training images are JPEG with the quantisation tables of quality 95 and no chroma subsampling (4:4:4), 640 x 512. The Ironbow versions are saved with the same settings.", "",
         "## Round trip gray -> Ironbow -> back, all valid pixels of the 1,046 training images", "",
         f"Valid pixels: {tot['n_valid']:,}; masked pixels (gray value <= 8): {tot['n_masked']:,} ({tot['n_masked'] / (tot['n_valid'] + tot['n_masked']):.1%}).", "",
         "| conversion back to gray | mean absolute error | median | 90% | 99% | largest | plan / earlier report |", "|---|---|---|---|---|---|---|"]
    ref = {"BT.601, no JPEG": "4.06", "straight line, no JPEG": "0.92", "inverse table, no JPEG": "0.41", "BT.601, JPEG 95": "4.11", "straight line, JPEG 95": "0.94", "inverse table, JPEG 95": "0.50"}
    stats = {}
    for name in ref:
        h = tot[name].astype(np.float64)
        cdf = np.cumsum(h) / h.sum()
        q = lambda p: int(np.searchsorted(cdf, p))
        stats[name] = dict(mae=float((h * np.arange(256)).sum() / h.sum()), p50=q(0.5), p90=q(0.9), p99=q(0.99), max=int(np.nonzero(h)[0].max()))
        s_ = stats[name]
        L.append(f"| {name} | {s_['mae']:.2f} | {s_['p50']} | {s_['p90']} | {s_['p99']} | {s_['max']} | {ref[name]} |")
    L += ["", "## Clipping and masks", "",
          f"- Valid pixels whose luminance after the Ironbow JPEG is <= 8 (they would look masked): {tot['valid_dark']:,} ({tot['valid_dark'] / tot['n_valid']:.3%}); they are kept valid (set to 9).",
          f"- Masked pixels that the JPEG lifts above 8: {tot['masked_bright']:,} ({tot['masked_bright'] / max(tot['n_masked'], 1):.3%}); they are set back to their original value.",
          f"- Inverse table at its ends: {tot['inv_at_0']:,} valid pixels at 0, {tot['inv_at_255']:,} at 255 ({(tot['inv_at_0'] + tot['inv_at_255']) / tot['n_valid']:.3%}).",
          "- The mask of every version is the mask of the original image (enforced).", "",
          "## Crops", "",
          f"Order: whole image transformed, then the box cut (same integer box, same rotation to portrait), then 96 x 96 area average. Cutting the gray image again gives the stored crop exactly in "
          f"{same:,} of {len(stored):,} rows ({small} boxes smaller than 3 pixels keep the stored crop).", ""]
    json.dump(dict(stats=stats, same=same, n=len(stored), small=int(small), tot={k: (v if isinstance(v, int) else None) for k, v in tot.items()}), open(os.path.join(OUT, "prep.json"), "w"), indent=1)
    # picture: a few labelled training hotspots in the four versions
    ids = [i for i in np.nonzero(D["y"])[0][:: max(1, int(D["y"].sum()) // 8)]][:8]
    row = lambda i: np.hstack([cv2.resize(x, (128, 128), interpolation=cv2.INTER_NEAREST) for x in (cv2.merge([stored[i]] * 3), C["I1"][i], cv2.merge([C["I2"][i]] * 3), cv2.merge([C["I3"][i]] * 3))])
    cv2.imwrite(os.path.join(OUT, "examples_hotspots.jpg"), np.vstack([row(i) for i in ids]))
    L += ["Picture `examples_hotspots.jpg`: eight labelled training hotspots, columns gray / Ironbow / BT.601 of Ironbow / inverse table.", ""]
    open(os.path.join(OUT, "ironbow_preprocessing_audit.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def stage_feat():
    from dino_feats import Extractor
    ex = Extractor()
    for r in REPS[1:]:
        p = os.path.join(OUT, f"feat_{r}.npy")
        if os.path.exists(p):
            continue
        c = np.load(os.path.join(OUT, f"crops_{r}.npy"))
        get = (lambda i: cv2.cvtColor(c[i], cv2.COLOR_BGR2RGB)) if r == "I1" else (lambda i: cv2.cvtColor(c[i], cv2.COLOR_GRAY2RGB))
        np.save(p, ex(get, len(c)))
        print("features", r, len(c), flush=True)
    p = os.path.join(OUT, "feat_test_fc_native.npy")
    if not os.path.exists(p):
        z = np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))
        meta = json.loads(str(z["meta"]))
        rows = [i for i, m in enumerate(meta) if m["colour"]]
        crops = np.zeros((len(rows), 96, 96, 3), np.uint8)
        by = {}
        for k, i in enumerate(rows):
            by.setdefault(meta[i]["key"], []).append((k, i))
        for key, ks in by.items():
            im = cv2.imread(os.path.join(ROOT, "data", key), cv2.IMREAD_COLOR)
            for k, i in ks:
                x0, y0, x1, y1 = [int(round(t)) for t in meta[i]["box"]]
                c0 = im[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
                c = recrop(im, (x0, y0, x1, y1), c0.shape[1] > c0.shape[0])
                crops[k] = c if c is not None else cv2.merge([z["crop"][i]] * 3)
        np.save(os.path.join(OUT, "crops_test_fc_native.npy"), crops)
        np.save(os.path.join(OUT, "rows_test_fc.npy"), np.array(rows))
        np.save(p, ex(lambda i: cv2.cvtColor(crops[i], cv2.COLOR_BGR2RGB), len(crops)))
        print("features of the false-colour test boxes (native colour)", len(crops), flush=True)


def stage_eval():
    import sub_build as sb
    import tta_eval as E
    from dr_bench import ap as AP, load
    from dr_fusion import best_thr
    D = load()
    Y, G, IMG = D["y"], D["g"], D["img"]
    s = sb.scores()
    F = {"I0": E.dload("IR_gt"), "remap": E.dload("IR_gt_iron")}
    for r in REPS[1:]:
        F[r] = np.load(os.path.join(OUT, f"feat_{r}.npy")).astype(np.float32)
    sites, pos_sites = D["sites"], sorted(set(G[Y]))
    Lg = {(c, r): np.zeros(len(Y)) for c in CFG for r in REPS}
    for site in sites:
        tr, te = G != site, G == site
        for c, parts in CFG.items():
            P = E.fit_params(np.concatenate([F[p][tr] for p in parts]), np.concatenate([Y[tr]] * len(parts)))
            for r in REPS:
                Lg[(c, r)][te] = E.logit(P, F[r][te])
        print("fold", site, flush=True)
    sig = E.sig
    d0 = float(np.abs(sig(Lg[("Deployed", "I0")]) - s["D"]).max())
    np.savez_compressed(os.path.join(OUT, "oof_logits.npz"), **{f"{c}|{r}": Lg[(c, r)].astype(np.float32) for c in CFG for r in REPS})

    def measure(sc):
        """DINOv3 alone -> dict with per-site AP, macro, worst, pooled, transferred F1 and counts, false alarms per 1000 normal panels"""
        f1, tp, fp, fn, pred = E.transferred(Y, G, sc)
        per = {g: AP(Y[G == g], sc[G == g]) for g in pos_sites}
        return dict(per=per, macro=float(np.mean(list(per.values()))), worst=float(min(per.values())), pooled=AP(Y, sc), f1=f1, tp=tp, fp=fp, fn=fn,
                    prec=tp / max(tp + fp, 1), rec=tp / max(tp + fn, 1), fp1000=1000 * fp / int((~Y).sum()), pred=pred)
    M = {k: measure(sig(v)) for k, v in Lg.items()}
    ctrl = M[("Deployed", "I0")]

    def rec_at_fp(sc, nfp):
        o = np.argsort(-sc, kind="stable")
        k = np.searchsorted(np.cumsum(~Y[o]), nfp, side="right")
        return float(Y[o][:k].sum() / Y.sum())
    # ---- matrix csv (per fold) + summary table
    with open(os.path.join(OUT, "ironbow_representation_matrix.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "seed", "train_representation", "eval_representation", "panels", "hotspots", "AP", "precision", "recall", "F1", "TP", "FP", "FN", "threshold"])
        for (c, r), v in Lg.items():
            sc = sig(v)
            for site in sites:
                m = G == site
                thr = best_thr(Y[~m], sc[~m])
                pr = sc[m] >= thr
                tp, fp, fn = int((pr & Y[m]).sum()), int((pr & ~Y[m]).sum()), int((~pr & Y[m]).sum())
                w.writerow([site, "deterministic linear fit (Adam, 400 full-batch steps)", c, RNAME[r], int(m.sum()), int(Y[m].sum()), "" if not Y[m].any() else f"{AP(Y[m], sc[m]):.4f}",
                            f"{tp / max(tp + fp, 1):.4f}", "" if not Y[m].any() else f"{tp / max(tp + fn, 1):.4f}", f"{2 * tp / max(2 * tp + fp + fn, 1):.4f}", tp, fp, fn, f"{thr:.4f}"])
    L = ["# Plan 17, phase 1: DINOv3 linear layers on gray and on Ironbow input [training data, labels, every site held out]", "",
         f"26,698 panels, 444 hotspots, 12 sites; hotspots exist in {len(pos_sites)} sites ({', '.join(pos_sites)}). The backbone is frozen; a row is one linear layer, a column the version of the held-out "
         "panels it is scored on.", f"**Control check.** The deployed recipe scored on gray differs from the stored held-out DINOv3 scores by at most {d0:.6f}.", "",
         "## Matrix: macro AP over the four sites with hotspots (DINOv3 alone)", "", "| trained on \\ scored on | " + " | ".join(RNAME[r] for r in REPS) + " |", "|---|---|---|---|---|"]
    for c in CFG:
        L.append(f"| {c}{' (gray + brightness-remapped gray copies)' if c == 'Deployed' else ' (gray + Ironbow)' if c == 'Mixed' else ''} | " + " | ".join(f"{M[(c, r)]['macro']:.3f}" for r in REPS) + " |")
    L += ["", "## The same, pooled AP over all 26,698 held-out panels", "", "| trained on \\ scored on | " + " | ".join(RNAME[r] for r in REPS) + " |", "|---|---|---|---|---|"]
    for c in CFG:
        L.append(f"| {c} | " + " | ".join(f"{M[(c, r)]['pooled']:.3f}" for r in REPS) + " |")
    L += ["", "## Matched pairs in detail (layer scored on the version it was trained on, and the cross cases)", "",
          "| trained on | scored on | AP G01 | G02 | G03 | G04 | worst site | transferred F1 | precision | recall | hotspots found / missed | false alarms | per 1,000 normal panels | recall at the control's number of false alarms |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    show = [("Deployed", "I0"), ("Gray", "I0"), ("Ironbow", "I1"), ("BT.601", "I2"), ("Inverse", "I3"), ("Mixed", "I0"), ("Mixed", "I1"), ("Gray", "I1"), ("Ironbow", "I0"), ("Deployed", "I1"), ("Deployed", "I2"), ("Deployed", "I3")]
    for c, r in show:
        m = M[(c, r)]
        L.append(f"| {c} | {RNAME[r]} | " + " | ".join(f"{m['per'][g]:.3f}" for g in pos_sites) + f" | {m['worst']:.3f} | {m['f1']:.3f} | {m['prec']:.2f} | {m['rec']:.2f} | {m['tp']} / {m['fn']} | {m['fp']} | "
                 f"{m['fp1000']:.1f} | {rec_at_fp(sig(Lg[(c, r)]), ctrl['fp']):.2f} |")
    L.append("")
    # ---- diagnostics
    size = np.array([np.sqrt(max(m["box"][2] - m["box"][0], 1) * max(m["box"][3] - m["box"][1], 1)) for m in D["meta"]])
    cosd = lambda a, b: 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    dp = {r: cosd(F["I0"], F[r]) for r in REPS[1:]}
    Dg = ["# Plan 17: diagnostics [training data, labels]", "", "## Embedding shift: 1 − cosine between the DINOv3 features of the gray panel and of another version of the same panel", "",
          "For comparison (plan/16): growing the box by 2% gives a median of 0.18, a brightness change of ±10 gives 0.003.", "",
          "| panels | number | gray vs Ironbow: median / 90% / 99% | gray vs BT.601 of Ironbow: median | gray vs inverse table: median |", "|---|---|---|---|---|"]
    q3 = np.quantile(size, [1 / 3, 2 / 3])
    groups = [("all", np.ones(len(Y), bool)), ("hotspots", Y), ("normal panels", ~Y)] + [(f"site {g}", G == g) for g in sites] + \
             [(f"hotspot pattern '{p}'", Y & (D["pattern"] == p)) for p in sorted(set(D["pattern"][Y])) if p] + \
             [(f"small (side < {q3[0]:.0f} px)", size < q3[0]), ("medium", (size >= q3[0]) & (size < q3[1])), (f"large (side >= {q3[1]:.0f} px)", size >= q3[1])]
    for name, m in groups:
        if m.sum() == 0:
            continue
        Dg.append(f"| {name} | {int(m.sum()):,} | {np.median(dp['I1'][m]):.3f} / {np.quantile(dp['I1'][m], .9):.3f} / {np.quantile(dp['I1'][m], .99):.3f} | {np.median(dp['I2'][m]):.4f} | {np.median(dp['I3'][m]):.4f} |")
    Dg += ["", "## Score shift: the same layer on the gray panel and on its Ironbow version", "",
           "| layer | probability change: mean / median / 90% / 99% | logit change: median size / 99% | mean signed logit change: hotspots / normal panels | decisions at 0.5: normal → hotspot | hotspot → normal | "
           "true hotspots at ≥ 0.5: gray → Ironbow | normal panels at ≥ 0.5: gray → Ironbow |", "|---|---|---|---|---|---|---|---|"]
    for c in ("Deployed", "Gray", "Ironbow", "Mixed"):
        a, b = Lg[(c, "I0")], Lg[(c, "I1")]
        pa, pb = sig(a), sig(b)
        d = np.abs(pb - pa)
        Dg.append(f"| {c} | {d.mean():.4f} / {np.median(d):.4f} / {np.quantile(d, .9):.3f} / {np.quantile(d, .99):.3f} | {np.median(np.abs(b - a)):.2f} / {np.quantile(np.abs(b - a), .99):.2f} | "
                  f"{(b - a)[Y].mean():+.2f} / {(b - a)[~Y].mean():+.2f} | {int(((pa < .5) & (pb >= .5)).sum()):,} | {int(((pa >= .5) & (pb < .5)).sum()):,} | "
                  f"{int((pa[Y] >= .5).sum())} → {int((pb[Y] >= .5).sum())} | {int((pa[~Y] >= .5).sum()):,} → {int((pb[~Y] >= .5).sum()):,} |")
    Dg.append("")
    # ---- ensemble
    R, J, E4 = s["R"], s["J"], s["E4"]
    cand = {"control: deployed layer on gray": sig(Lg[("Deployed", "I0")]), "clean Gray layer on gray": sig(Lg[("Gray", "I0")]), "Ironbow layer on Ironbow": sig(Lg[("Ironbow", "I1")]),
            "Mixed layer on gray": sig(Lg[("Mixed", "I0")]), "Mixed layer on Ironbow": sig(Lg[("Mixed", "I1")]), "Mixed layer, mean of the two logits": sig((Lg[("Mixed", "I0")] + Lg[("Mixed", "I1")]) / 2),
            "Inverse layer on inverse table": sig(Lg[("Inverse", "I3")]), "BT.601 layer on BT.601": sig(Lg[("BT.601", "I2")])}
    four = lambda d: (R + d + J + E4) / 4
    base4 = four(cand["control: deployed layer on gray"])
    rs = np.random.RandomState(0)
    rows_of = [np.nonzero(IMG == i)[0] for i in range(IMG.max() + 1)]
    boots = [np.concatenate([rows_of[i] for i in rs.randint(0, len(rows_of), len(rows_of))]) for _ in range(500)]

    def boot(a, b):
        d = np.array([AP(Y[ix], a[ix]) - AP(Y[ix], b[ix]) for ix in boots])
        return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    f0 = E.transferred(Y, G, base4)
    En = ["# Plan 17: the DINOv3 score replaced inside the four-score mean [training data, labels, every site held out]", "",
          "Four-score mean = (ResNet + DINOv3 + hand-made J + network E4) / 4; only the DINOv3 score changes. Interval: 90%, images resampled 500 times (panels of one image stay together).", "",
          "| DINOv3 score | DINOv3 alone: macro AP / pooled AP | four-score AP | change against the control | 90% interval | transferred F1 | hotspots found / missed | false alarms | hotspots gained / lost against the control | "
          "false alarms gained / removed | as a fifth score: AP | transferred F1 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for name, d in cand.items():
        s4 = four(d)
        f1, tp, fp, fn, pred = E.transferred(Y, G, s4)
        lo, hi = boot(s4, base4) if not name.startswith("control") else (0.0, 0.0)
        s5 = (R + cand["control: deployed layer on gray"] + J + E4 + d) / 5
        f5 = E.transferred(Y, G, s5)
        m = measure(d)
        res[name] = dict(ap4=AP(Y, s4), d=AP(Y, s4) - AP(Y, base4), lo=lo, hi=hi, f1=f1, tp=tp, fp=fp, fn=fn, ap5=AP(Y, s5), f5=f5[0], macro=m["macro"], pooled=m["pooled"])
        En.append(f"| {name} | {m['macro']:.3f} / {m['pooled']:.3f} | {AP(Y, s4):.4f} | {AP(Y, s4) - AP(Y, base4):+.4f} | {lo:+.4f} .. {hi:+.4f} | {f1:.3f} | {tp} / {fn} | {fp} | "
                  f"{int((pred & ~f0[4] & Y).sum())} / {int((~pred & f0[4] & Y).sum())} | {int((pred & ~f0[4] & ~Y).sum())} / {int((~pred & f0[4] & ~Y).sum())} | {AP(Y, s5):.4f} | {f5[0]:.3f} |")
    works = [n for n, r in res.items() if not n.startswith("control") and r["lo"] > 0 and r["f1"] >= res["control: deployed layer on gray"]["f1"]]
    En += ["", f"**Declared test ('it works'): four-score AP higher with the whole interval above 0 and no loss of transferred F1.** Candidates that pass: {', '.join(works) if works else 'none'}.", ""]
    # ---- real false colour, no labels
    pn = os.path.join(OUT, "feat_test_fc_native.npy")
    if os.path.exists(pn):
        rows = np.load(os.path.join(OUT, "rows_test_fc.npy"))
        Ft = E.dload("IR_test")
        col = s["colour"]
        assert (np.nonzero(col)[0] == rows).all()
        T_conv, T_nat, T_gray = Ft[col], np.load(pn).astype(np.float32), Ft[~col]
        pi = os.path.join(IB.OUT, "feat_test_fc", "t0.npy")
        T_inv = np.load(pi).astype(np.float32) if os.path.exists(pi) else None
        # common basis from training features only
        base = np.concatenate([F["I0"], F["I1"]])
        mu, sd = base.mean(0), base.std(0) + 1e-4
        U = np.linalg.svd(((base - mu) / sd)[:: 4], full_matrices=False)[2][:64].T
        pr = lambda X: ((X - mu) / sd) @ U

        def fd(a, b):
            a, b = pr(a), pr(b)
            ma, mb, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
            ev = np.linalg.eigvals(ca @ cb)
            return float(((ma - mb) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(np.clip(ev.real, 0, None)).sum())
        site_ref = [fd(F["I0"][G == g], F["I0"][G != g]) for g in sites if (G == g).sum() >= 300]
        site_ref1 = [fd(F["I1"][G == g], F["I1"][G != g]) for g in sites if (G == g).sum() >= 300]
        En += ["## Check on the real false-colour test boxes [test, no labels; nothing is fitted on them]", "",
               f"{len(rows):,} boxes on the 200 false-colour test images, cut from the original colour image ('native') and, as today, from its BT.601 gray version ('converted').", "",
               "Distance between feature clouds (Fréchet distance in a 64-dimensional basis computed from training features only; smaller = more alike):", "",
               "| training panels | test boxes | distance |", "|---|---|---|",
               f"| gray | false colour, converted to gray (today's pipeline) | {fd(F['I0'], T_conv):.0f} |",
               f"| Ironbow (synthetic) | false colour, native colour | {fd(F['I1'], T_nat):.0f} |"]
        if T_inv is not None and len(T_inv) == len(rows):
            En.append(f"| gray | false colour, inverse table | {fd(F['I0'], T_inv):.0f} |")
        En += [f"| gray | gray test images | {fd(F['I0'], T_gray):.0f} |",
               f"| gray, 11 sites | gray, the held-out training site (range over {len(site_ref)} sites) | {min(site_ref):.0f} – {max(site_ref):.0f} |",
               f"| Ironbow, 11 sites | Ironbow, the held-out training site | {min(site_ref1):.0f} – {max(site_ref1):.0f} |", ""]
        c_syn, c_real = cosd(F["I1"], F["I2"]), cosd(T_nat, T_conv)
        v_syn, v_real = F["I1"].mean(0) - F["I2"].mean(0), T_nat.mean(0) - T_conv.mean(0)
        En += [f"Does synthetic colour move the features as real colour does? Colour version against its own BT.601 gray version, 1 − cosine per panel: synthetic training panels median {np.median(c_syn):.3f} "
               f"(90%: {np.quantile(c_syn, .9):.3f}); real false-colour boxes median {np.median(c_real):.3f} (90%: {np.quantile(c_real, .9):.3f}). "
               f"Cosine between the two mean shifts: {float(v_syn @ v_real / (np.linalg.norm(v_syn) * np.linalg.norm(v_real))):.2f}.", ""]
        # layers fitted on all training panels, applied to the test boxes
        Pd = E.fit_params(np.concatenate([F["I0"], F["remap"]]), np.concatenate([Y, Y]))
        Pi = E.fit_params(F["I1"], Y)
        Pm = E.fit_params(np.concatenate([F["I0"], F["I1"]]), np.concatenate([Y, Y]))
        d_dep = sig(E.logit(Pd, T_conv))
        chk = float(np.abs(d_dep - s["d"][col]).max())
        tj = s["j"][col]
        from scipy.stats import spearmanr
        from dr_bench import auc as AUC
        v16 = (s["is_hs"] | (s["is_panel"] & sb.v16_mark()[0]))[col]
        top = lambda x: set(np.argsort(-x)[:int(v16.sum())].tolist())
        te4 = lambda d: (s["r"][col] + d + tj + s["e4"][col]) / 4
        ref4 = te4(d_dep)
        En += [f"Layers fitted on all training panels and applied to the false-colour boxes. The deployed layer on the converted boxes reproduces the stored test score (largest difference {chk:.4f}).", "",
               "| DINOv3 score on the false-colour boxes | boxes ≥ 0.5 | rank correlation with the deployed score | agreement with the hand-made measure (AUC for J ≥ 0.5) | of v16's "
               f"{int(v16.sum())} false-colour hotspots: score ≥ 0.5 | four-score mean: the {int(v16.sum())} highest boxes shared with the deployed four-score mean |", "|---|---|---|---|---|---|"]
        tests = [("deployed layer, converted gray (today)", d_dep), ("deployed layer, native colour", sig(E.logit(Pd, T_nat))), ("Ironbow layer, native colour", sig(E.logit(Pi, T_nat))),
                 ("Mixed layer, native colour", sig(E.logit(Pm, T_nat))), ("Mixed layer, converted gray", sig(E.logit(Pm, T_conv))),
                 ("Mixed layer, mean of the two logits", sig((E.logit(Pm, T_nat) + E.logit(Pm, T_conv)) / 2))]
        if T_inv is not None and len(T_inv) == len(rows):
            tests.append(("deployed layer, inverse table", sig(E.logit(Pd, T_inv))))
        for name, d in tests:
            En.append(f"| {name} | {int((d >= .5).sum()):,} | {spearmanr(d, d_dep)[0]:.2f} | {AUC(tj >= .5, d):.3f} | {int((d[v16] >= .5).sum())} | {len(top(te4(d)) & top(ref4))} |")
        jr = AUC(s["J"] >= .5, s["D"])
        En += ["", f"For scale: on the held-out training panels the deployed DINOv3 score agrees with the hand-made measure (J ≥ 0.5) with AUC {jr:.3f}; {int((s['j'][col] >= .5).sum()):,} false-colour boxes have J ≥ 0.5.", ""]
        np.savez_compressed(os.path.join(OUT, "test_fc_scores.npz"), **{n: d.astype(np.float32) for n, d in tests})
    json.dump(dict(control_max_diff=d0, matrix={f"{c}|{r}": {k: v for k, v in M[(c, r)].items() if k != "pred"} for c in CFG for r in REPS}, ensemble=res, works=works), open(os.path.join(OUT, "eval.json"), "w"), indent=1)
    open(os.path.join(OUT, "ironbow_representation_matrix.md"), "w").write("\n".join(L) + "\n")
    open(os.path.join(OUT, "ironbow_diagnostics.md"), "w").write("\n".join(Dg) + "\n")
    open(os.path.join(OUT, "ironbow_ensemble_report.md"), "w").write("\n".join(En) + "\n")
    print("\n".join(L + Dg + En))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prep", "feat", "eval"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"prep": stage_prep, "feat": stage_feat, "eval": stage_eval}[a.stage]()
