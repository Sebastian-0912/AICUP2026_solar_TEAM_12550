"""The two candidate shifts of analysis/xm_align.py tested on every false-colour shot, with a local search around each.

Mode B (x_eo = 2.4 x_ir + 233, y_eo = 2.4 y_ir - 64) fits 173 of 200 shots with an agreement of 0.85 or more and is better than
mode A by more than 0.05 in 64 shots (the reverse in 4): the cameras sit in a fixed position to each other.
Output: outputs/xmodal/align_modes.npy.  Next: analysis/xm_assoc.py
Usage (repo root, env AICUP): python analysis/xm_align_modes.py
"""
import os, sys, numpy as np, cv2, collections
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xm_align as A
ROOT = A.ROOT
XM = A.XM
def local(args):
    """best agreement within +-40 px (step 8) and scale +-0.1 around a given transform"""
    st, a0, tx0, ty0 = args
    cv2.setNumThreads(1)
    me, mi = A.masks(st); H, W = me.shape; best = (-1, a0, tx0, ty0)
    for a in (a0 - 0.1, a0 - 0.05, a0, a0 + 0.05, a0 + 0.1):
        for tx in np.arange(tx0 - 48, tx0 + 49, 8):
            for ty in np.arange(ty0 - 48, ty0 + 49, 8):
                M = np.float32([[a / 4, 0, tx / 4], [0, a / 4, ty / 4]])
                w = cv2.warpAffine(mi, M, (W, H), flags=cv2.INTER_NEAREST); area = cv2.warpAffine(np.ones_like(mi), M, (W, H), flags=cv2.INTER_NEAREST) > 0.5
                if area.sum() < 0.2 * H * W: continue
                sc = float(((w > 0.5) == (me > 0.5))[area].mean())
                if sc > best[0]: best = (sc, a, tx, ty)
    return st, best
if __name__ == '__main__':
    res = np.load(XM + '/align.npy', allow_pickle=True)
    import sub_build as sb
    s = sb.scores(); colour = s['colour']; dom = s['dom']
    by = collections.defaultdict(list)
    for j, d in enumerate(dom): by[os.path.basename(d['key'])[:-4]].append(j)
    fc = [r[0] for r in res if colour[by[r[0]][0]]]
    out = {}
    for name, (a0, tx0, ty0) in (('mode A', (2.38, -175, -68)), ('mode B', (2.38, 225, -68))):
        with Pool(20) as p: r = dict(p.map(local, [(st, a0, tx0, ty0) for st in fc], chunksize=2))
        v = np.array([r[st][0] for st in fc]); out[name] = r
        print(name, 'local-search agreement: median %.3f, p10 %.3f, >= 0.85: %d of %d' % (np.median(v), np.percentile(v, 10), int((v >= .85).sum()), len(v)), '| refined a/tx/ty medians', np.median(np.array([r[st][1:] for st in fc]), 0).round(1))
    va, vb = np.array([out['mode A'][st][0] for st in fc]), np.array([out['mode B'][st][0] for st in fc])
    print('frames where A >= B:', int((va >= vb).sum()), ' A better by > 0.05:', int((va > vb + .05).sum()), ' B better by > 0.05:', int((vb > va + .05).sum()), ' max(A, B) median %.3f' % np.median(np.maximum(va, vb)))
    np.save(XM + '/align_modes.npy', np.array([(st,) + out['mode A'][st] + out['mode B'][st] for st in fc], dtype=object), allow_pickle=True)
