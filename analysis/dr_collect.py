"""Collect the training runs of analysis/dr_train.py into bench tables (mean and spread over seeds).

For every experiment and seed, the held-out scores of the requested folds are put together and scored with dr_bench.evaluate
(one pooled threshold over the evaluated sites). Columns with "_pal" use the scores after the palette remap of the crops.
Outputs: outputs/domain_representation/runs_<name>.{md,json}; oof_runs_<name>.npz (seed-averaged held-out scores)
Usage: python analysis/dr_collect.py [screen|all] [exp ...]
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr_bench import OUT, SCREEN, baselines, evaluate, load

KEYS = ["AP", "F1_best", "R_at_5fp", "FPk_free_R80", "img_AUC", "top1", "all_recall", "AP_G02", "AP_G04", "AP_G01", "AP_G03"]


def collect(folds, exps=None, key="score"):
    D = load()
    res = {}
    for d in sorted(glob.glob(os.path.join(OUT, "runs", "*"))):
        e = os.path.basename(d)
        if exps and e not in exps:
            continue
        seeds = sorted({int(os.path.basename(f).split("_s")[1][:-5]) for f in glob.glob(os.path.join(d, "*_s*.json"))})
        rows = {}
        for s in seeds:
            sc = np.full(len(D["y"]), np.nan)
            ok = True
            for f in folds:
                p = os.path.join(d, f"{f}_s{s}.npz")
                if not os.path.exists(p) or not os.path.exists(p[:-4] + ".json"):
                    ok = False
                    break
                z = np.load(p)
                sc[z["idx"]] = z[key]
            if ok:
                rows[s] = sc
        if rows:
            res[e] = rows
    return res


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "screen"
    exps = sys.argv[2:] or None
    folds = list(SCREEN) if mode == "screen" else load()["sites"]
    out = {}
    lines = [f"### Training runs, held-out folds: {' '.join(folds)} (mean ± standard deviation over seeds)", "",
             "| experiment | seeds | " + " | ".join(KEYS) + " | AP after palette remap | seconds per run |", "|---|---|" + "---|" * (len(KEYS) + 2)]
    R, Rp = collect(folds, exps), collect(folds, exps, "score_pal")
    avg = {}
    for e, rows in R.items():
        ev = [evaluate(sc, folds) for sc in rows.values()]
        evp = [evaluate(sc, folds)["AP"] for sc in Rp[e].values()]
        secs = [json.load(open(f))["train_seconds"] for f in glob.glob(os.path.join(OUT, "runs", e, "*.json"))]
        cell = lambda k: "–" if k not in ev[0] or ev[0][k] != ev[0][k] else (f"{np.mean([r[k] for r in ev]):.1f} ± {np.std([r[k] for r in ev]):.1f}" if k == "FPk_free_R80"
                                                                           else f"{np.mean([r[k] for r in ev]):.3f} ± {np.std([r[k] for r in ev]):.3f}")
        lines.append(f"| {e} | {len(ev)} | " + " | ".join(cell(k) for k in KEYS) + f" | {np.mean(evp):.3f} ± {np.std(evp):.3f} | {np.mean(secs):.0f} |")
        out[e] = dict(seeds=len(ev), **{k: [float(r.get(k, float('nan'))) for r in ev] for k in KEYS}, AP_pal=[float(v) for v in evp])
        avg[e] = np.mean(np.stack(list(rows.values())), 0)
        ens = evaluate(avg[e], folds)
        out[e]["seed_average"] = {k: float(ens.get(k, float("nan"))) for k in KEYS}
    lines += ["", "Reference on the same folds (frozen P0 scores, one run each):", "", "| method | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for k, v in baselines().items():
        r = evaluate(v, folds)
        lines.append(f"| {k} | " + " | ".join("–" if c not in r or r[c] != r[c] else (f"{r[c]:.1f}" if c == "FPk_free_R80" else f"{r[c]:.3f}") for c in KEYS) + " |")
    lines += ["", "Seed-averaged scores of each experiment (the scores of all seeds averaged per panel, then scored):", "", "| experiment | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for e in R:
        r = out[e]["seed_average"]
        lines.append(f"| {e} | " + " | ".join("–" if r[c] != r[c] else (f"{r[c]:.1f}" if c == "FPk_free_R80" else f"{r[c]:.3f}") for c in KEYS) + " |")
    print("\n".join(lines))
    open(os.path.join(OUT, f"runs_{mode}.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(OUT, f"runs_{mode}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, f"oof_runs_{mode}.npz"), **{e: v.astype(np.float32) for e, v in avg.items()})


if __name__ == "__main__":
    main()
