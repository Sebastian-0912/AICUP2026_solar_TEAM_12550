"""Plan 21, step 2: every feature and score of the hotspot method computed again for a row geometry (analysis/nb_boxes.py).

A chain folder (<out>, made by nb_boxes.py) gets:
  test.npz          96 x 96 crop of each thermal row's box + median of its neighbours' crops        (analysis/hs_crops.py: crop, build)
  feat_test.npz     hand-made features of the crops                                                  (analysis/hs_domain.py: extract)
  resnet_s{k}.npy   ResNet (deployed design, 3 deterministic seeds, trained on the training crops)   (analysis/p17_resnet.py, variant R0d)
  e4_s{k}.npy       network E4, saved weights                                                        (analysis/predict_weights.py: network_e4)
  dino/<view>.npy   DINOv3 features of the stored crop and of 9 views                                (analysis/tta_views.py)
  glare_eo.npy      share of each EO row's box in a glare region of its EO picture                   (analysis/eo_glare_region.py)
  eo_of.npy         the EO row under each thermal row (-1 = none)                                    (analysis/xm_assoc.py, analysis/eo_gate.py)
--check (the chain on the OLD boxes, <out> = outputs/nb_check): everything is recomputed with this code and compared with the stored
arrays of the v50 chain; differences are written to <out>/check.json. DINOv3 features are recomputed for the rows of 100 random images
only and compared; the stored features are then used, so that the file built from the check chain can be compared with v50 exactly.
Without --check (new boxes): rows of images whose boxes did not change copy their stored crops and DINOv3 features; all other rows are
recomputed. Rows flagged 'dup' (our box inside the teammate's outlines) do not enter the neighbour median.
Usage (repo root, env AICUP, GPU): python analysis/nb_feats.py --out outputs/nb_check --check --stage crops domain eo e4 dino
                                   python analysis/nb_feats.py --out outputs/nb --stage crops domain eo e4 dino
                                   python analysis/nb_feats.py --stage resnet --outs outputs/nb_check outputs/nb
"""
import argparse, collections, json, os, random, sys, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(ROOT, "outputs/crops/IR/test.npz")
G9 = ["fh", "fv", "r180", "tx-", "tx+", "ty-", "ty+", "s+", "s-"]
SEEDS = (0, 1, 2)


def note(out, **kw):
    p = os.path.join(out, "check.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d.update(kw)
    json.dump(d, open(p, "w"), indent=1)
    print("CHECK", json.dumps(kw), flush=True)


def load_rows(out):
    return json.load(open(os.path.join(out, "rows_ir.json"))), json.load(open(os.path.join(out, "rows_eo.json")))


# ------------------------------------------------------------------ crops
def _replay(rng, name):
    """advance the generator as analysis/hs_crops.py does while it builds the gt and det sets before the test set"""
    meta = json.loads(str(np.load(os.path.join(ROOT, "outputs/crops/IR", name + ".npz"))["meta"]))
    n = collections.Counter()
    order = []
    for m in meta:
        if m["stem"] not in n:
            order.append(m["stem"])
        n[m["stem"]] += 1
    for st in order:
        if n[st] - 1 > 30:
            for _ in range(n[st]):
                rng.choice(n[st] - 1, 30, replace=False)


def stage_crops(out, check):
    import hs_crops as HC
    dst = os.path.join(out, "test.npz")
    if os.path.exists(dst):
        return
    rows, _ = load_rows(out)
    z = np.load(OLD)
    oc, on, om = z["crop"], z["nb"], json.loads(str(z["meta"]))
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[r["key"]].append(i)
    N, S = len(rows), 96
    crop, nb = np.zeros((N, S, S), np.uint8), np.zeros((N, S, S), np.uint8)
    n_nb, nocrop = np.zeros(N, int), np.zeros(N, bool)
    copied = 0
    if check:
        rng = np.random.default_rng(0)
        _replay(rng, "gt"), _replay(rng, "det")
        items = []
        for k in sorted(by):
            gray = cv2.imread(os.path.join(ROOT, "baseline/outputs/test_IR_gray", os.path.basename(k)), cv2.IMREAD_GRAYSCALE)
            items.append((gray, [(tuple(rows[i]["box"]), {}) for i in by[k]]))
        c, n, m = HC.build(items, S, rng)
        assert len(c) == N
        crop, nb, n_nb = c, n, np.array([q["n_nb"] for q in m])
        note(out, crops_rows=N, crops_identical=int((crop.reshape(N, -1) == oc.reshape(N, -1)).all(1).sum()), nb_identical=int((nb.reshape(N, -1) == on.reshape(N, -1)).all(1).sum()))
    else:
        for ii, k in enumerate(sorted(by)):
            ids = by[k]
            if all(rows[i]["src"] == "ours" and not rows[i]["dup"] for i in ids):                 # nothing changed in this image: the stored crops
                crop[ids], nb[ids], n_nb[ids] = oc[ids], on[ids], [om[i]["n_nb"] for i in ids]
                copied += len(ids)
                continue
            gray = cv2.imread(os.path.join(ROOT, "baseline/outputs/test_IR_gray", os.path.basename(k)), cv2.IMREAD_GRAYSCALE)
            rng = np.random.default_rng(1000 + ii)
            cs = [HC.crop(gray, rows[i]["box"], S) for i in ids]
            good = [j for j, c in enumerate(cs) if c is not None and not rows[ids[j]]["dup"]]      # neighbours: real modules only
            for j, i in enumerate(ids):
                if cs[j] is None:
                    nocrop[i] = True
                    continue
                others = [cs[q] for q in good if q != j]
                if len(others) > 30:
                    others = [others[q] for q in rng.choice(len(others), 30, replace=False)]
                crop[i] = cs[j]
                nb[i] = np.median(np.stack(others), 0).astype(np.uint8) if others else cs[j]
                n_nb[i] = len(others)
        print(f"crops: {N} rows, {copied} copied from the stored crops (unchanged images), {N - copied} cut again, no crop (side under 3 px): {int(nocrop.sum())}", flush=True)
    meta = [dict(key=r["key"], idx=r["idx"], colour=r["colour"], box=r["box"], n_nb=int(n_nb[i]), dup=r["dup"], src=r["src"], nocrop=bool(nocrop[i])) for i, r in enumerate(rows)]
    np.savez(dst, crop=crop, nb=nb, meta=json.dumps(meta))


def load_set(out):
    z = np.load(os.path.join(out, "test.npz"))
    return z["crop"], z["nb"], json.loads(str(z["meta"]))


# ------------------------------------------------------------------ hand-made features
def stage_domain(out, check):
    import hs_domain as hd
    if os.path.exists(os.path.join(out, "feat_test.npz")):
        return
    hd.CROPS, hd.OUT = out, out                                                            # extract() reads <CROPS>/test.npz and caches in <OUT>/feat_test.npz
    F = hd.extract("test", ["orig"])[0]["orig"]
    if check:
        ref = np.load(os.path.join(ROOT, "outputs/hs_domain/feat_test.npz"))["orig"]
        note(out, domain_max_abs_diff=float(np.abs(F - ref).max()))


# ------------------------------------------------------------------ EO side: glare share per EO row, EO row under each thermal row
def stage_eo(out, check):
    if os.path.exists(os.path.join(out, "eo_of.npy")):
        return
    from multiprocessing import Pool
    import ck_register as R
    import eo_gate as EG
    import eo_glare_region as GR
    rows, erows = load_rows(out)
    ebox = np.array([r["box"] for r in erows], np.float32)
    by = collections.defaultdict(list)
    for i, r in enumerate(erows):
        by[os.path.basename(r["key"])[:-4]].append(i)
    stems = sorted(by)
    with Pool(24) as pool:
        res = pool.map(GR._image, [(os.path.join(ROOT, "data/test/EO/image", s + ".jpg"), ebox[by[s]].tolist()) for s in stems], chunksize=8)
    g = np.zeros(len(erows), np.float32)
    for s, (vals, _) in zip(stems, res):
        g[by[s]] = vals
    np.save(os.path.join(out, "glare_eo.npy"), g)
    live = {s: np.array([i for i in by[s] if not erows[i]["dup"]]) for s in stems}          # a thermal panel is looked up among the real EO modules
    modes = np.load(os.path.join(ROOT, "outputs/xmodal/align_modes.npy"), allow_pickle=True)
    tf = {r[0]: ((r[6], r[7], r[8]) if r[5] >= 0.8 else (2.4, 233.0, -64.0)) for r in modes}
    gray_stems = sorted({os.path.basename(r["key"])[:-4] for r in rows if not r["colour"]})
    alg = EG.align_gray(gray_stems)
    eo_of = np.full(len(rows), -1)
    for k, r in enumerate(rows):
        st = os.path.basename(r["key"])[:-4]
        if r["colour"]:
            if st not in tf:
                continue
            a, tx, ty = tf[st]
        else:
            ag, a, tx, ty = alg[st]
            if ag < 0.85:
                continue
        if st not in live or len(live[st]) == 0:
            continue
        b = r["box"]
        pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
        if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
            eo_of[k] = R.hit(pt, ebox, live[st])
    np.save(os.path.join(out, "eo_of.npy"), eo_of)
    if check:
        col = np.array([r["colour"] for r in rows])
        ref_g = np.load(os.path.join(ROOT, "outputs/eo_hint/glare_test.npy"))
        ref = np.load(os.path.join(ROOT, "outputs/xmodal/eo_of.npy"))
        note(out, glare_max_abs_diff=float(np.abs(g - ref_g).max()), eo_of_false_colour_differs=int((eo_of[col] != ref[col]).sum()), eo_of_mapped=int((eo_of >= 0).sum()))


def _medv(a):
    """median brightness (largest colour channel, visible pixels) of the 160 x 160 crop of every EO box of one image: analysis/eo_hint.py::eo_feat 'medV'"""
    from crack_crops import crop
    cv2.setNumThreads(1)
    path, boxes = a
    img = cv2.imread(path)
    out = []
    for b in boxes:
        c = crop(img, b, 160)
        if c is None:
            out.append(0.0)
            continue
        v = c.max(2).astype(np.float32)
        ok = v > 8
        out.append(float(np.median(v[ok])) if ok.sum() >= 200 else 0.0)
    return out


def box_tf(rows):
    """scale + shift that carries a thermal row into its EO image, per image stem (same sources as stage_eo); None if the shot is not aligned"""
    import eo_gate as EG
    modes = np.load(os.path.join(ROOT, "outputs/xmodal/align_modes.npy"), allow_pickle=True)
    tf = {r[0]: ((r[6], r[7], r[8]) if r[5] >= 0.8 else (2.4, 233.0, -64.0)) for r in modes}
    alg = EG.align_gray(sorted({os.path.basename(r["key"])[:-4] for r in rows if not r["colour"]}))
    out = {}
    for r in rows:
        st = os.path.basename(r["key"])[:-4]
        if st not in out:
            out[st] = (tf.get(st) if r["colour"] else (alg[st][1:] if alg[st][0] >= 0.85 else None))
    return out


def stage_boxglare(out, check):
    """Reflection measure on the thermal row's own box carried into the EO image (analysis/eo_glare2.py): no EO module is needed and a
    broad white area counts as glare. -> box_glare.npz (box_cap, box_std, box_bz, valid per thermal row)"""
    p = os.path.join(out, "box_glare.npz")
    if os.path.exists(p):
        return
    import eo_glare2 as G2
    rows, _ = load_rows(out)
    tf = box_tf(rows)
    by, paths = {}, {}
    for k, r in enumerate(rows):
        st = os.path.basename(r["key"])[:-4]
        ep = os.path.join(ROOT, "data/test/EO/image", st + ".jpg")
        if tf[st] is None or not os.path.exists(ep):
            continue
        a, tx, ty = tf[st]
        b = r["box"]
        ks, bs = by.setdefault(st, ([], []))
        ks.append(k)
        bs.append([a * b[0] + tx, a * b[1] + ty, a * b[2] + tx, a * b[3] + ty])
        paths[st] = ep
    B = G2.box_measures(paths, by)
    B = {k: np.r_[v, np.zeros(len(rows) - len(v), v.dtype)] for k, v in B.items()}
    np.savez(p, **B)
    print(f"box glare: rows {len(rows):,}, measured {int(B['valid'].sum()):,}, capped share >= 0.20: {int((B['box_cap'] >= .2).sum()):,}, v50 definition >= 0.20: {int((B['box_std'] >= .2).sum()):,}", flush=True)


def stage_eobright(out, check):
    """EO brightness of every EO row (input of 'module brighter than the other modules of its EO image', analysis/eo_more_learned.py)"""
    if os.path.exists(os.path.join(out, "eo_medv.npy")):
        return
    from multiprocessing import Pool
    _, erows = load_rows(out)
    by = collections.defaultdict(list)
    for i, r in enumerate(erows):
        by[r["key"]].append(i)
    keys = sorted(by)
    with Pool(24) as pool:
        res = pool.map(_medv, [(os.path.join(ROOT, "data", k), [erows[i]["box"] for i in by[k]]) for k in keys], chunksize=8)
    v = np.zeros(len(erows), np.float32)
    for k, r in zip(keys, res):
        v[by[k]] = r
    np.save(os.path.join(out, "eo_medv.npy"), v)
    if check:
        ref = np.load(os.path.join(ROOT, "outputs/eo_hint/feat_test.npz"))["f"][:, 3]
        note(out, eo_medv_max_abs_diff=float(np.abs(v - ref).max()), eo_medv_rows_differ=int((np.abs(v - ref) > 0.5).sum()))
        print("EO brightness against the stored values (outputs/eo_hint/feat_test.npz): max abs diff", float(np.abs(v - ref).max()), "| rows that differ by more than 0.5:", int((np.abs(v - ref) > 0.5).sum()), flush=True)


# ------------------------------------------------------------------ network E4 (saved weights)
def stage_e4(out, check):
    import torch
    import dr_train
    from predict_weights import weights
    if all(os.path.exists(os.path.join(out, f"e4_s{k}.npy")) for k in SEEDS):
        return
    crop, nb, _ = load_set(out)
    cfg = dict(dr_train.BASE, **dr_train.EXPS["E4"])
    D = dict(crop=crop, nb=nb, y=np.zeros(len(crop), bool))
    side = np.zeros((len(crop), len(dr_train.PHYS)), np.float32)
    cin = {"raw": 2, "legacy": 3, "domain": 5}[cfg["input"]]
    src = os.path.join(dr_train.OUT, "runs", "E4")
    for k in SEEDS:
        model = dr_train.Net(cin, cfg["input"] == "legacy" or cfg["fuse"]).cuda()
        model.load_state_dict(weights(os.path.join(src, f"all_s{k}.pt")))
        with torch.no_grad():
            p, _ = dr_train.predict(model, D, np.arange(len(crop)), cfg, side)
        np.save(os.path.join(out, f"e4_s{k}.npy"), p.astype(np.float32))
        if check:
            ref = np.load(os.path.join(src, f"all_s{k}_test.npz"))["score"]
            note(out, **{f"e4_s{k}_max_abs_diff": float(np.abs(p - ref).max())})


# ------------------------------------------------------------------ ResNet, 3 seeds (trained again, deterministic; weights saved this time)
def stage_resnet(outs):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, WeightedRandomSampler
    import p17_resnet as PR
    wdir = os.path.join(ROOT, "outputs/nb_models")
    os.makedirs(wdir, exist_ok=True)
    for seed in SEEDS:
        if all(os.path.exists(os.path.join(o, f"resnet_s{seed}.npy")) for o in outs):
            continue
        t0 = time.time()
        variant, fold, epochs, steps, bs = "R0d", "all", 10, 150, 128                        # the lines of p17_resnet.run, unchanged
        wpath = os.path.join(wdir, f"resnet_R0d_all_s{seed}.pt")
        if os.path.exists(wpath):                                                           # weights of an earlier run of this stage: the same models for every chain folder
            model = PR.Net(3).cuda()
            model.load_state_dict(torch.load(wpath, map_location="cuda"))
        else:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
            torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
            crop, nb, col, Y, G = PR.data()
            col = PR.RGBView(col)
            tr = np.nonzero(G != fold)[0]
            y = Y[tr]
            w = np.where(y, 1.0 / max(y.sum(), 1), 3.0 / (~y).sum())
            dl = DataLoader(PR.DS(crop[tr], nb[tr], PR._Sub(col, tr), y, variant, True, seed=seed), batch_size=bs, num_workers=6, drop_last=True,
                            sampler=WeightedRandomSampler(torch.tensor(w), steps * bs, replacement=True, generator=torch.Generator().manual_seed(seed)), worker_init_fn=PR._winit)
            model = PR.Net(3).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * steps)
            lossf = nn.BCEWithLogitsLoss()
            for ep in range(epochs):
                model.train()
                for x, s, t in dl:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = lossf(model(x.cuda(non_blocking=True), s.cuda()).float(), t.cuda())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
            torch.save(model.state_dict(), wpath)
        # the stored test scores of this seed, in row order, for the determinism check
        zs = np.load(os.path.join(PR.OUT, f"R0d_all_s{seed}.npz"))
        rows_fc = np.load(os.path.join(PR.P17, "rows_test_fc.npy"))
        ref = np.zeros(len(np.load(OLD)["crop"]), np.float32)
        ref[rows_fc] = zs["test_p"]
        ref[np.setdiff1d(np.arange(len(ref)), rows_fc)] = zs["testgray"]
        for o in outs:
            c, n, _ = load_set(o)
            p = PR.predict(model, c, n, None, variant, "p").astype(np.float32)
            np.save(os.path.join(o, f"resnet_s{seed}.npy"), p)
            if len(p) == len(ref) and os.path.basename(o.rstrip("/")) == "nb_check":
                note(o, **{f"resnet_s{seed}_max_abs_diff": float(np.abs(p - ref).max()), f"resnet_s{seed}_mean_abs_diff": float(np.abs(p - ref).mean())})
        print(f"ResNet seed {seed}: {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ DINOv3, stored crop + 9 views
def stage_dino(out, check, sample=100):
    import tta_views as TV
    from dino_feats import Extractor
    d = os.path.join(out, "dino")
    os.makedirs(d, exist_ok=True)
    views = ["t0"] + G9
    if all(os.path.exists(os.path.join(d, v + ".npy")) for v in views):
        return
    crop, _, meta = load_set(out)
    z = np.load(OLD)
    oc, om = z["crop"], json.loads(str(z["meta"]))
    N, N0 = len(crop), len(oc)
    ibox = lambda b: [int(round(t)) for t in b]
    same = np.zeros(N, bool)
    same[:N0] = [(crop[i] == oc[i]).all() and ibox(meta[i]["box"]) == ibox(om[i]["box"]) for i in range(N0)]
    if check:
        keys = sorted({m["key"] for m in meta})
        pick = set(np.random.default_rng(0).choice(keys, sample, replace=False).tolist())
        todo = np.array([i for i, m in enumerate(meta) if m["key"] in pick])
        assert same.all(), "the check chain must have the stored crops"
    else:
        todo = np.nonzero(~same)[0]
    print(f"DINOv3: {N} rows, {len(todo)} to compute, {int(same.sum())} with stored features", flush=True)
    stored = lambda v: np.load(os.path.join(ROOT, "outputs/plan16/feat/test", v + ".npy"))
    tc, tm = crop[todo], [meta[i] for i in todo]
    G, fall = TV.geo_crops(tc, tm, ["t0"] + TV.GEO)
    ok = np.array([not m.get("nocrop", False) for m in tm])
    t0_same = int((G["t0"].reshape(len(tc), -1) == tc.reshape(len(tc), -1)).all(1)[ok].sum())
    assert t0_same == int(ok.sum()), "re-made crops do not reproduce the crops of this chain"
    ex = Extractor()
    rgb = lambda c: cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
    diffs = {}
    for v in views:
        t = time.time()
        if v == "t0":
            get = lambda i: rgb(tc[i])
        elif v in TV.FLIP:
            get = lambda i, v=v: rgb(TV.flip(tc[i], v))
        else:
            get = lambda i, v=v: rgb(G[v][i])
        f = ex(get, len(tc))
        full = np.zeros((N, f.shape[1]), np.float16)
        st = stored(v)
        full[np.nonzero(same)[0]] = st[np.nonzero(same)[0]]
        if check:
            dd = np.abs(f.astype(np.float32) - st[todo].astype(np.float32))
            diffs[v] = [float(dd.max()), float(dd.mean())]
        else:
            full[todo] = f
        np.save(os.path.join(d, v + ".npy"), full)
        print(f"   view {v}: {time.time() - t:.0f} s", flush=True)
    if check:
        note(out, dino_rows_compared=int(len(todo)), dino_feature_max_mean_abs_diff_per_view=diffs, dino_fallbacks=fall)
    else:
        print("fallbacks to the stored crop per view (box under 3 px):", fall, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--outs", nargs="*", default=[])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stage", nargs="+", required=True)
    a = ap.parse_args()
    out = os.path.join(ROOT, a.out) if a.out else None
    for st in a.stage:
        t = time.time()
        if st == "resnet":
            stage_resnet([os.path.join(ROOT, o) for o in a.outs])
        else:
            dict(crops=stage_crops, domain=stage_domain, eo=stage_eo, eobright=stage_eobright, boxglare=stage_boxglare, e4=stage_e4, dino=stage_dino)[st](out, a.check)
        print(f"STAGE_DONE {st} {a.out or a.outs} {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
