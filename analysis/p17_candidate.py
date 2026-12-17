"""Side result of plan/17 phase 2: the deployed ResNet design averaged over three deterministic seeds, as a hotspot candidate.

The deployed ResNet score comes from one model per held-out site (one launch, not deterministic). R0d of analysis/p17_resnet.py is the
same design and recipe trained with seeds 0, 1, 2; the candidate score is the mean of the three probabilities. Nothing else changes: no
colour, same inputs, same rule (thresholds refitted on the held-out scores as for every candidate; on false colour the same number of
panels as v16, ranked by the new four-score mean).
Labelled table [training data, every site held out]: the four-score mean with the stored scores, with the 3-seed ResNet, with DINOv3
averaged over 10 views (v29 / v42), and with both.
Files (crack boxes of v41 in all of them; the builder must reproduce v41 and v42 byte for byte first):
  v44  v41 + 3-seed ResNet
  v45  v41 + 3-seed ResNet + DINOv3 view averaging (= v42 + 3-seed ResNet)
  v46  v41 with the DINOv3 score of the FALSE-COLOUR boxes taken from the layer trained on gray + Ironbow (plan/17 phase 1, 'Mixed'),
       mean of its logit on the native colour crop and on the gray-converted crop; gray images and the other three scores unchanged.
       On training data this layer is neutral in the four-score mean (-0.0008); it changes which false-colour boxes rank highest.
Outputs: outputs/ironbow_plan17/resnet_seed_candidate.md, submissions/20261201_v44.., v45.. (never overwritten)
Usage (repo root, env AICUP): python analysis/p17_candidate.py
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_register as R
import sub_build as sb
import tta_eval as E
from ck_resnet import OUT as CK
from dr_bench import ROOT, ap as AP, load
from p17_resnet import OUT as RN, P17, SEEDS


def main():
    D = load()
    Y, G, IMG, sites = D["y"], D["g"], D["img"], D["sites"]
    s = sb.scores()
    colour, is_hs, is_panel = s["colour"], s["is_hs"], s["is_panel"]
    # 3-seed ResNet: held-out and test
    per = []
    for seed in SEEDS:
        p = np.full(len(Y), np.nan)
        for f in sites:
            z = np.load(os.path.join(RN, f"R0d_{f}_s{seed}.npz"))
            p[z["idx"]] = z["p"]
        per.append(p)
    R3 = np.mean(per, 0)
    rows_fc = np.load(os.path.join(P17, "rows_test_fc.npy"))
    rows_g = np.setdiff1d(np.arange(len(colour)), rows_fc)
    r3 = np.zeros(len(colour))
    for seed in SEEDS:
        z = np.load(os.path.join(RN, f"R0d_all_s{seed}.npz"))
        r3[rows_fc] += z["test_p"] / len(SEEDS)
        r3[rows_g] += z["testgray"] / len(SEEDS)
    Dt = np.load(os.path.join(ROOT, "outputs/plan16/gt_variants.npz"))["G9_logit"].astype(np.float64)
    dt = np.load(os.path.join(ROOT, "outputs/plan16/test_scores_G9_logit.npz"))["dino_tta"].astype(np.float64)
    four = lambda r, d: (r + d + s["J"] + s["E4"]) / 4
    rs = np.random.RandomState(0)
    rows_of = [np.nonzero(IMG == i)[0] for i in range(IMG.max() + 1)]
    boots = [np.concatenate([rows_of[i] for i in rs.randint(0, len(rows_of), len(rows_of))]) for _ in range(500)]
    base = four(s["R"], s["D"])

    def boot(a):
        d = np.array([AP(Y[ix], a[ix]) - AP(Y[ix], base[ix]) for ix in boots])
        return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    L = ["# The deployed ResNet averaged over three seeds, as a hotspot candidate", "",
         "## Labelled [training data, every site held out, true boxes]", "",
         "| four-score mean with | AP | change | 90% interval (images resampled) | transferred F1 | hotspots found / missed | false alarms |", "|---|---|---|---|---|---|---|"]
    for name, r, d in (("stored scores (v16 / v41)", s["R"], s["D"]), ("3-seed ResNet (v44)", R3, s["D"]), ("DINOv3 over 10 views (v29 / v42)", s["R"], Dt), ("3-seed ResNet + DINOv3 over 10 views (v45)", R3, Dt)):
        x = four(r, d)
        f1, tp, fp, fn, _ = E.transferred(Y, G, x)
        lo, hi = boot(x) if name[0] != "s" else (0, 0)
        L.append(f"| {name} | {AP(Y, x):.4f} | {AP(Y, x) - AP(Y, base):+.4f} | " + (f"{lo:+.4f} .. {hi:+.4f}" if name[0] != "s" else "–") + f" | {f1:.3f} | {tp} / {fn} | {fp} |")
    seeds_txt = " / ".join(f"{AP(Y, four(p, s['D'])):.4f}" for p in per)
    L += ["", f"Four-score AP with one seed of the retrained ResNet at a time: {seeds_txt} (stored: {AP(Y, base):.4f}).", ""]
    # crack part of v41
    rows, stems, img, paths, box, rof = R.setup("test")
    crack = np.load(os.path.join(CK, "tracks.npz"))["crack"]
    cand = np.load(os.path.join(CK, "candidates_2frames.npz"), allow_pickle=True)["add"]
    add = {(k, int(i)): sb.CRACK_BOARD for k, i in cand}
    far = [(f"test/EO/image/{rows[i]['stem']}.jpg", int(rows[i]["idx"])) for i in np.nonzero(crack)[0] if len(rof[img[i]]) > 40]
    m16 = sb.v16_mark()[0]
    fc = is_panel & colour
    n_fc = int((m16 & fc).sum())

    def marks(Rh, Dh, rt, dtest, match=None):
        m, t3, t4, x4 = sb.rule_marks(Rh, Dh, s["J"], s["E4"], rt, dtest, s["j"], s["e4"], colour)
        if match if match is not None else not (Rh is s["R"] and Dh is s["D"]):          # same number of false-colour panels as v16
            idx = np.nonzero(fc)[0]
            m = m.copy()
            m[fc] = False
            m[idx[np.argsort(-x4[idx], kind="stable")[:n_fc]]] = True
        return m, t3, t4
    build = lambda m: sb.build((is_hs | (is_panel & m)) & is_panel, crack_add=add, crack_del=far)
    read = lambda v: open(glob.glob(os.path.join(ROOT, "submissions", f"*_{v}_*.json"))[0], encoding="utf-8").read()
    ok41 = sb.text(build(marks(s["R"], s["D"], s["r"], s["d"])[0])) == read("v41")
    ok42 = sb.text(build(marks(s["R"], Dt, s["r"], dt)[0])) == read("v42")
    L += [f"## Test [no labels]", "", f"Builder check: reproduces v41 byte for byte: {ok41}; reproduces v42 byte for byte: {ok42}.", ""]
    assert ok41 and ok42
    hot41 = is_hs | (is_panel & m16)
    L += ["| file | change against v41 | thresholds (three-score / four-score) | hotspots: gray / false colour | hotspots added / removed against v41: gray | false colour |", "|---|---|---|---|---|---|"]
    dmix = s["d"].copy()
    dmix[rows_fc] = np.load(os.path.join(P17, "test_fc_scores.npz"))["Mixed layer, mean of the two logits"]
    for ver, name, what, Rh, Dh, rt, dtest in (("v44", "20261201_v44_v41-plus-resnet-3seeds.json", "ResNet score = mean of 3 seeds", R3, s["D"], r3, s["d"]),
                                               ("v45", "20261201_v45_v41-plus-resnet-3seeds-dino-tta-G9.json", "ResNet mean of 3 seeds + DINOv3 over 10 views", R3, Dt, r3, dt),
                                               ("v46", "20261201_v46_v41-plus-dino-colour-on-falsecolour.json", "false-colour boxes: DINOv3 layer trained on gray + Ironbow, native colour and gray averaged", s["R"], s["D"], s["r"], dmix)):
        m, t3, t4 = marks(Rh, Dh, rt, dtest, match=True)
        hot = is_hs | (is_panel & m)
        sub = build(m)
        sb.write(sub, name, os.path.join(ROOT, "outputs", ver))
        n = sb.counts(sub)
        L.append(f"| `{name}` | {what} | {t3:.3f} / {t4:.3f} | {int((hot & ~colour).sum())} / {int((hot & colour).sum())} | +{int((hot & ~hot41 & ~colour).sum())} / −{int((hot41 & ~hot & ~colour).sum())} | "
                 f"+{int((hot & ~hot41 & colour).sum())} / −{int((hot41 & ~hot & colour).sum())} |")
        L.append(f"| | objects: {sum(n.values()):,} (panel {n['solar_panel']:,} / hotspot {n['hotspot']:,} / crack {n['crack']}) | | | | |")
    from scipy.stats import spearmanr
    L += ["", f"The 3-seed ResNet score on the test boxes against the stored one: rank correlation {spearmanr(r3, s['r'])[0]:.2f} (gray {spearmanr(r3[~colour], s['r'][~colour])[0]:.2f}, "
          f"false colour {spearmanr(r3[colour], s['r'][colour])[0]:.2f}); boxes ≥ 0.5: {int((r3 >= .5).sum())} against {int((s['r'] >= .5).sum())}.", ""]
    open(os.path.join(P17, "resnet_seed_candidate.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
