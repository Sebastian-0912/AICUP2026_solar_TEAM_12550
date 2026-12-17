"""B3 (end): ways to combine hotspot scores, on held-out scores of all 12 sites (analysis/dr_bench.py).

Inputs: the frozen P0 out-of-fold scores (ResNet, DINOv3 linear, hand-made gap+strip) and, if present, held-out scores of
the hand-made variants (oof_hand.npz) and of trained networks (oof_runs_all.npz).
Combinations: larger of, mean, mean of ranks inside the image, logistic regression on the logits (fitted on the other 11
sites' held-out scores: cross-fitted, the first-level models of those sites have seen the evaluated site).
"nested F1" = pooled F1 when the threshold for each evaluated site is the best-F1 threshold of the OTHER 11 sites.
Usage: python analysis/dr_fusion.py
"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr_bench import OUT, baselines, evaluate, load, table

D = load()
Y, G, IMG, SITES = D["y"], D["g"], D["img"], D["sites"]


def best_thr(y, s):
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    tp, fp = np.cumsum(ys), np.cumsum(~ys)
    return float(s[o][np.argmax(2 * tp / (tp + fp + y.sum()))])


def nested_f1(s):
    pred = np.zeros(len(Y), bool)
    thr = {}
    for site in SITES:
        te = G == site
        thr[site] = best_thr(Y[~te], s[~te])
        pred[te] = s[te] >= thr[site]
    tp, fp, fn = int((pred & Y).sum()), int((pred & ~Y).sum()), int((~pred & Y).sum())
    free = np.isin(G, [t for t in SITES if not Y[G == t].any()])
    return dict(nested_F1=2 * tp / max(2 * tp + fp + fn, 1), nested_P=tp / max(tp + fp, 1), nested_R=tp / max(tp + fn, 1),
                nested_FPk_free=1000 * float((pred & free).sum()) / free.sum(), thr_min=min(thr.values()), thr_max=max(thr.values()))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def stack(cols):
    from sklearn.linear_model import LogisticRegression
    X = np.stack([logit(c) for c in cols], 1)
    s = np.zeros(len(Y))
    for site in SITES:
        te = G == site
        s[te] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X[~te], Y[~te]).predict_proba(X[te])[:, 1]
    return s


def main():
    B = baselines()
    res, dom, dino = B["ResNet (P0)"], B["hand-made gap+strip (P0)"], B["DINOv3 linear (P0)"]
    S = collections.OrderedDict()
    S["hand-made gap+strip (P0)"] = dom
    S["current rule as a score: max(ResNet, DINOv3, hand-made^69)"] = np.maximum(np.maximum(res, dino), dom ** 69)   # 0.99^69 = 0.5: hand >= 0.99 <=> score >= 0.5
    S["max(ResNet, DINOv3)"] = np.maximum(res, dino)
    S["mean(ResNet, DINOv3, hand-made)"] = (res + dino + dom) / 3
    S["mean(ResNet, hand-made)"] = (res + dom) / 2
    S["mean(DINOv3, hand-made)"] = (dino + dom) / 2
    S["mean(max(ResNet, DINOv3), hand-made)"] = (np.maximum(res, dino) + dom) / 2
    S["logistic regression on (ResNet, DINOv3, hand-made)"] = stack([res, dino, dom])
    p = os.path.join(OUT, "oof_hand.npz")
    hj = None
    if os.path.exists(p):
        H = np.load(p)
        for k in H.files:
            if k[:2] in ("E ", "J ", "K "):
                h = H[k].astype(np.float64)
                if k[:2] == "J ":
                    hj = h
                S[f"hand-made variant {k[:1]} alone"] = h
                S[f"mean(ResNet, DINOv3, hand-made variant {k[:1]})"] = (res + dino + h) / 3
    p = os.path.join(OUT, "oof_runs_all.npz")
    if os.path.exists(p):
        N = np.load(p)
        for k in N.files:
            n = N[k].astype(np.float64)
            if np.isnan(n).any():
                continue
            S[f"network {k} (seeds averaged)"] = n
            S[f"mean(network {k}, hand-made)"] = (n + dom) / 2
            S[f"mean(network {k}, DINOv3, hand-made)"] = (n + dino + dom) / 3
            S[f"mean(network {k}, ResNet, DINOv3, hand-made)"] = (n + res + dino + dom) / 4
            if hj is not None:
                S[f"mean(network {k}, hand-made variant J)"] = (n + hj) / 2
                S[f"mean(network {k}, ResNet, DINOv3, hand-made variant J)"] = (n + res + dino + hj) / 4
    rows = []
    for k, s in S.items():
        r = evaluate(s)
        r.update(nested_f1(s))
        rows.append((k, r))
    cols = ["AP", "F1_05", "F1_best", "nested_F1", "nested_P", "nested_R", "nested_FPk_free", "R_at_5fp", "img_AUC", "top1", "all_recall", "AP_G01", "AP_G02", "AP_G03", "AP_G04"]
    txt = "## Combining hotspot scores [held-out, 12 sites, true boxes]\n\n" + table(rows, cols=cols) + "\n"
    print(txt)
    open(os.path.join(OUT, "fusion.md"), "w").write(txt)
    json.dump({k: r for k, r in rows}, open(os.path.join(OUT, "fusion.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "oof_fusion.npz"), **{f"s{i}": s.astype(np.float32) for i, s in enumerate(S.values())}, names=np.array(list(S)))
    if hj is not None:
        rule_vs_fused(res, dino, dom, (res + dino + hj) / 3)


def rule_vs_fused(res, dino, dom, f):
    """Panel by panel: the rule of v11 with its fixed thresholds against the fused score with the threshold of the other 11 sites."""
    rule = (np.maximum(res, dino) >= 0.5) | (dom >= 0.99)
    fus = np.zeros(len(Y), bool)
    for site in SITES:
        te = G == site
        fus[te] = f[te] >= best_thr(Y[~te], f[~te])
    hs = [t for t in SITES if Y[G == t].any()]
    sets = [("current rule (ResNet or DINOv3 >= 0.5, or hand-made >= 0.99)", rule), ("fused score, threshold from the other sites", fus),
            ("both mark the panel", rule & fus), ("only the rule marks it (replacing the rule would drop these)", rule & ~fus),
            ("only the fused score marks it (these would be added)", fus & ~rule), ("either marks it (rule + additions)", rule | fus)]
    out, lines = {}, ["## Current rule against the fused score, panel by panel [held-out, 12 sites, true boxes]", "",
                      "Fused score = mean(ResNet, DINOv3, hand-made J).", "",
                      "| set of panels | panels | true hotspots | precision | recall | F1 | " + " | ".join(f"{t}: panels / hotspots" for t in hs) + " | hotspot-free sites: panels |",
                      "|---|---|---|---|---|---|" + "---|" * (len(hs) + 1)]
    for name, m in sets:
        tp = int((m & Y).sum())
        r = dict(n=int(m.sum()), tp=tp, precision=tp / max(int(m.sum()), 1), recall=tp / int(Y.sum()), F1=2 * tp / (int(m.sum()) + int(Y.sum())),
                 sites={t: [int((m & (G == t)).sum()), int((m & Y & (G == t)).sum())] for t in hs}, free=int((m & ~np.isin(G, hs)).sum()))
        out[name] = r
        lines.append(f"| {name} | {r['n']} | {tp} | {r['precision']:.3f} | {r['recall']:.3f} | {r['F1']:.3f} | "
                     + " | ".join(f"{r['sites'][t][0]} / {r['sites'][t][1]}" for t in hs) + f" | {r['free']} |")
    print("\n".join(lines))
    open(os.path.join(OUT, "fusion_rule_vs_fused.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(OUT, "fusion_rule_vs_fused.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
