"""EO and thermal frames of the same shot: where does the thermal frame sit inside the EO frame? (exploratory, 2026-11-30)

Both images are black outside the modules. The thermal mask is scaled (EO pixels per thermal pixel from 1.6 to 3.4) and shifted over the
EO mask; the best agreement inside the overlap is kept per shot. For the 200 false-colour shots the scale is 2.35 - 2.40 in most
frames and the shift has two modes that differ by two table widths (a regular array fits in more than one place).
Output: outputs/xmodal/align.npy (stem, agreement, scale, shift x, shift y).  Next: analysis/xm_align_modes.py
Usage (repo root, env AICUP): python analysis/xm_align.py
"""
import os, sys, numpy as np, cv2, collections
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, 'outputs/xmodal')
os.makedirs(XM, exist_ok=True)
def masks(st):
    eo = cv2.imread(f'{ROOT}/data/test/EO/image/{st}.jpg', cv2.IMREAD_GRAYSCALE); ir = cv2.imread(f'{ROOT}/data/test/IR/image/{st}.jpg')
    me = cv2.resize((eo > 8).astype(np.float32), (480, 270), interpolation=cv2.INTER_AREA)
    mi = (ir.max(2) > 20).astype(np.float32)
    return me, mi
def best(st):
    cv2.setNumThreads(1)
    me, mi = masks(st); H, W = me.shape; out = None
    A = 2 * me - 1
    for a in np.arange(1.6, 3.4, 0.05):                       # EO pixels per IR pixel (full resolution)
        k = a / 4
        w, h = int(round(640 * k)), int(round(512 * k))
        B = cv2.resize(mi, (w, h), interpolation=cv2.INTER_AREA); Bs = 2 * B - 1
        # place B at offset (ty, tx) in a padded canvas; score = mean agreement over the overlap
        P = 200
        Ap = np.zeros((H + 2 * P, W + 2 * P), np.float32); Ap[P:P + H, P:P + W] = A
        Op = np.zeros_like(Ap); Op[P:P + H, P:P + W] = 1
        num = cv2.matchTemplate(Ap, Bs, cv2.TM_CCORR); den = cv2.matchTemplate(Op, np.ones_like(Bs), cv2.TM_CCORR)
        ok = den >= 0.5 * min(w * h, W * H)
        sc = np.where(ok, num / np.maximum(den, 1), -1)
        y, x = np.unravel_index(np.argmax(sc), sc.shape)
        if out is None or sc[y, x] > out[0]: out = (float(sc[y, x]), float(a), float((x - P) * 4), float((y - P) * 4))
    return st, out
if __name__ == '__main__':
    import sub_build as sb
    s = sb.scores(); dom = s['dom']; colour = s['colour']
    by = collections.defaultdict(list)
    for j, d in enumerate(dom): by[os.path.basename(d['key'])[:-4]].append(j)
    fc = sorted(st for st in by if colour[by[st][0]])
    gr = sorted(st for st in by if not colour[by[st][0]])[::10]
    with Pool(20) as p: res = p.map(best, fc + gr, chunksize=2)
    R_ = np.array([r[1] for r in res]); isfc = np.array([r[0] in set(fc) for r in res])
    np.save(XM + '/align.npy', np.array([(r[0],) + r[1] for r in res], dtype=object), allow_pickle=True)
    for name, m in (('false colour', isfc), ('gray (every 10th)', ~isfc)):
        q = R_[m]
        print(name, len(q), '| agreement score: median %.3f p10 %.3f | scale a: median %.2f IQR %.2f-%.2f | tx: median %.0f IQR %.0f..%.0f | ty: median %.0f IQR %.0f..%.0f' % (np.median(q[:, 0]), np.percentile(q[:, 0], 10), np.median(q[:, 1]), *np.percentile(q[:, 1], [25, 75]), np.median(q[:, 2]), *np.percentile(q[:, 2], [25, 75]), np.median(q[:, 3]), *np.percentile(q[:, 3], [25, 75])))
    good = R_[isfc & (R_[:, 0] >= 0.8)]
    print('false colour with score >= 0.8:', len(good), ' scale histogram:', np.histogram(good[:, 1], bins=np.arange(1.6, 3.45, 0.2))[0].tolist() if len(good) else [])
