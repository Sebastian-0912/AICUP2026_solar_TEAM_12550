"""Does something visible on the EO module go with a hotspot mark on the false-colour thermal panel above it? (exploratory)

Thermal panels are mapped onto EO modules with the per-shot transform of analysis/xm_align_modes.py (mode B; the fixed transform where
the fit is below 0.8). EO measures: bright spot against the median crop of the neighbouring modules (analysis/ck_resnet2.py --prep),
and the EO crack scores of analysis/ck_eval.py. Result (2026-11-30): 95% of the false-colour panels land on an EO module; panels over
the top 3% of EO modules are marked hotspot by v16 in 12% of the cases against 5.3% overall. A real link, too weak to decide a box.
Output: outputs/xmodal/eo_of.npy (EO test row per thermal test row, -1 = none), speck_nb.npy; tables on stdout.
Usage (repo root, env AICUP): python analysis/xm_assoc.py
"""
import os, sys, numpy as np, cv2, collections
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, 'outputs/xmodal')
import crack_cls as C
from ck_resnet import OUT, rows_of
_NB = None; _ROWS = None
def speck(i):
    cv2.setNumThreads(1)
    g = cv2.cvtColor(cv2.imread(os.path.join(C.CROPS, _ROWS[i]['path'])), cv2.COLOR_BGR2GRAY).astype(np.float32)
    nb = cv2.cvtColor(np.array(_NB[i]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    v = (g > 8) & (nb > 8)
    if v.sum() < 2000: return (0.0, 0.0)
    d = cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(nb, (0, 0), 2)
    d = d - np.median(d[v]); d[~cv2.erode(v.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)] = 0
    return (float(np.sort(d.ravel())[-30:].mean()), float((d > 30).sum()))
if __name__ == '__main__':
    import sub_build as sb
    _ROWS = rows_of('test'); _NB = np.load(OUT + '/nb_test.npy', mmap_mode='r')
    with Pool(24) as p: SP = np.array(p.map(speck, range(len(_ROWS)), chunksize=64))
    np.save(XM + '/speck_nb.npy', SP)
    import ck_register as R
    from emb_io import meta
    rows, stems, img, paths, box, rof = R.setup('test')
    s = sb.scores(); dom = s['dom']; colour = s['colour']
    M = meta('IR_test'); ib = np.array([m['box'] for m in M], np.float32)
    modes = np.load(XM + '/align_modes.npy', allow_pickle=True)
    tf = {r[0]: ((r[6], r[7], r[8]) if r[5] >= 0.8 else (2.4, 233.0, -64.0)) for r in modes}        # mode B, refined per frame
    sidx = {st: i for i, st in enumerate(stems)}
    eo_of = np.full(len(dom), -1)
    for j, d in enumerate(dom):
        st = os.path.basename(d['key'])[:-4]
        if st not in tf: continue
        a, tx, ty = tf[st]; cx, cy = (ib[j, 0] + ib[j, 2]) / 2, (ib[j, 1] + ib[j, 3]) / 2
        pt = (a * cx + tx, a * cy + ty)
        if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080: eo_of[j] = R.hit(pt, box, rof[sidx[st]])
    np.save(XM + '/eo_of.npy', eo_of)
    T = np.load(OUT + '/test.npz')
    s = sb.scores(); colour = s['colour']; m16, t3, t4, te4 = sb.v16_mark(); hot16 = s['is_hs'] | (s['is_panel'] & m16)
    fc = colour & (eo_of >= 0); r, d, j_, e4 = s['r'], s['d'], s['j'], s['e4']; k = np.maximum(eo_of, 0)
    feats = {'EO bright spot against the neighbours (strength)': SP[k, 0], 'EO bright-spot area': SP[k, 1], 'EO crack ResNet (5 seeds x flips)': T['Rf'][k], 'EO DINOv3 crack score (views)': T['D tta'][k]}
    print('quantiles of the EO strength under false-colour panels', np.percentile(SP[k, 0][fc], [50, 75, 90, 95, 99]).round(1).tolist())
    groups = [('v16 hotspot, from v11', s['is_hs']), ('v16 hotspot, added by the scores', hot16 & ~s['is_hs']), ('  only DINOv3 sees it', hot16 & (d >= .5) & (r < .1) & (e4 < .1) & (j_ < .2)), ('  hand-made J >= 0.5', hot16 & ~s['is_hs'] & (j_ >= .5)),
              ('not marked, four-score 0.10-0.18', ~hot16 & (te4 >= .10)), ('not marked, four-score < 0.10', ~hot16 & (te4 < .10))]
    for fname, f in feats.items():
        q90, q97 = np.percentile(f[fc], [90, 97])
        print(f'\n{fname}: share of panels above the 90% / 97% level of all false-colour panels ({q90:.2f} / {q97:.2f})')
        for name, m in groups:
            m = m & fc; print(f'   {name:36s} n {int(m.sum()):6d}  median {np.median(f[m]):7.2f}   >= 90%: {(f[m] >= q90).mean():6.1%}   >= 97%: {(f[m] >= q97).mean():6.1%}')
        hi = fc & (f >= q97)
        print(f'   reverse: of the {int(hi.sum())} panels above the 97% level: marked by v16 {hot16[hi].mean():.1%} (base {hot16[fc].mean():.1%}), four-score >= 0.10: {(te4[hi] >= .1).mean():.1%} (base {(te4[fc] >= .1).mean():.1%}), DINOv3 >= 0.5: {(d[hi] >= .5).mean():.1%} (base {(d[fc] >= .5).mean():.1%}), J >= 0.5: {(j_[hi] >= .5).mean():.1%} (base {(j_[fc] >= .5).mean():.1%})')
