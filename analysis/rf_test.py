"""Plan 22, step 5: the scores of the reflection-aware models for a chain folder (test side).

Needs <out>/cut.npz (analysis/rf_mask.py --set chain: the EO glare map carried into every thermal crop) and the all-site weights of
analysis/rf_train.py. Every thermal row is scored on its CLEANED crop (pixels under the glare map = no information):
  <out>/reflect/resnet_<arm>_s<k>.npy, e4_<arm>_s<k>.npy     the retrained networks, 3 seeds
  <out>/reflect/dino_clean_<view>.npy + idx.npy              DINOv3 features of the rows whose crop changed (10 views)
  <out>/reflect/feat_clean.npy                               hand-made measures, changed rows recomputed
Nothing that exists in the chain folder is overwritten.
scores() puts them together for analysis/nb_build.py --reflect.
Usage (repo root, env AICUP, GPU): python analysis/rf_test.py --out outputs/nb2 --arm B --e4 C
"""
import argparse, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rf_mask as RM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "outputs/reflect/models")
SEEDS = (0, 1, 2)
G9 = ["fh", "fv", "r180", "tx-", "tx+", "ty-", "ty+", "s+", "s-"]
rgb = lambda a: cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_GRAY2RGB)


def cleaned(out):
    import nb_feats as NF
    crop, nb, meta = NF.load_set(out)
    G, share, aligned, views = RM.load(os.path.join(out, "cut.npz"))
    cl = crop.copy()
    for i, g in G.items():
        cl[i][g] = 0
    return cl, nb, meta, G, share, views


def stage(out, arm, arm_e4):
    import torch
    import dr_train as DT
    import hs_domain as hd
    import p17_resnet as PR
    import rf_train as RT
    import tta_views as TV
    d = os.path.join(out, "reflect")
    os.makedirs(d, exist_ok=True)
    cl, nb, meta, G, share, views = cleaned(out)
    idx = np.array(sorted(G))
    for k in SEEDS:
        dst = os.path.join(d, f"resnet_{arm}_s{k}.npy")
        if not os.path.exists(dst):
            model = PR.Net(3).cuda()
            model.load_state_dict(torch.load(os.path.join(MODELS, f"resnet_{arm}_all_s{k}.pt"), map_location="cuda"))
            np.save(dst, PR.predict(model, cl, nb, None, "R0d", "p").astype(np.float32))
        dst = os.path.join(d, f"e4_{arm_e4}_s{k}.npy")
        if not os.path.exists(dst):
            model = DT.Net(5, False).cuda()
            model.load_state_dict(torch.load(os.path.join(MODELS, f"e4_{arm_e4}_all_s{k}.pt"), map_location="cuda"))
            np.save(dst, RT.e4_predict(model, cl, nb))
        print("networks, seed", k, flush=True)
    if not os.path.exists(os.path.join(d, "feat_clean.npy")):
        F = np.load(os.path.join(out, "feat_test.npz"))["orig"].copy()
        hd._C, hd._N = cl, nb
        for i in idx:
            F[i] = hd.feats((int(i), "orig"))
        np.save(os.path.join(d, "feat_clean.npy"), F)
    if not os.path.exists(os.path.join(d, "dino_clean_s-.npy")):
        from dino_feats import Extractor
        ex = Extractor()
        np.save(os.path.join(d, "idx.npy"), idx)
        for v in ["t0"] + G9:
            get = (lambda q: rgb(cl[idx[q]])) if v == "t0" else (lambda q, v=v: rgb(TV.flip(cl[idx[q]], v))) if v in TV.FLIP else (lambda q, v=v: rgb(views[v][int(idx[q])]))
            np.save(os.path.join(d, f"dino_clean_{v}.npy"), ex(get, len(idx)))
    print(f"reflect scores written: {d}; rows {len(cl):,}, cleaned rows {len(idx)}", flush=True)


def feat_clean(out):
    """hand-made measures of the chain folder with the rows under a glare map recomputed on their cleaned crop (cached)"""
    import hs_domain as hd
    dst = os.path.join(out, "reflect", "feat_clean.npy")
    if os.path.exists(dst):
        return np.load(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cl, nb, meta, G, share, views = cleaned(out)
    F = np.load(os.path.join(out, "feat_test.npz"))["orig"].copy()
    hd._C, hd._N = cl, nb
    for i in sorted(G):
        F[i] = hd.feats((int(i), "orig"))
    np.save(dst, F)
    return F


def scores(out, arm, arm_e4, Y):
    """-> ResNet mean, E4 mean, DINOv3 (10 views, logit mean; all-site layer of the arm), hand-made measures, removed share per row"""
    import rf_lin as RL
    import tta_eval as E
    d = os.path.join(out, "reflect")
    r3 = np.mean([np.load(os.path.join(d, f"resnet_{arm}_s{k}.npy")) for k in SEEDS], 0).astype(np.float64)
    e4 = np.mean([np.load(os.path.join(d, f"e4_{arm_e4}_s{k}.npy")) for k in SEEDS], 0).astype(np.float64)
    X, y, _ = RL.train_feats(arm, Y)
    P = E.fit_params(np.concatenate(X), np.concatenate(y))
    idx = np.load(os.path.join(d, "idx.npy"))
    Lt = {}
    for v in ["t0"] + G9:
        f = np.load(os.path.join(out, "dino", v + ".npy")).astype(np.float32)
        f[idx] = np.load(os.path.join(d, f"dino_clean_{v}.npy")).astype(np.float32)
        Lt[v] = E.logit(P, f)
    share = np.load(os.path.join(out, "cut.npz"))["share"].astype(float)
    return r3, e4, E.agg(Lt, G9, "logit"), np.load(os.path.join(d, "feat_clean.npy")), share


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/nb2")
    ap.add_argument("--arm", default="B")
    ap.add_argument("--e4", default=None)
    a = ap.parse_args()
    stage(os.path.join(ROOT, a.out), a.arm, a.e4 or a.arm)
