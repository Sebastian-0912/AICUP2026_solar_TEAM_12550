"""EO glare gate (user's proposal, 2026-12-02): a thermal hotspot decision whose EO module lies in a sun-reflection region is a false alarm.

Rule: a hotspot (from the detector or added by our scores) becomes a normal panel if at least 20% of the EO module under it lies in a
glare region of the EO picture of the same shot (analysis/eo_glare_region.py: pixels far brighter than the rest of that EO image after
the grid lines are smoothed away).
Training evidence [labels, every site held out; doc/eo_hint_report_2026-12-02.md section 9]: none of the 335 mapped hotspots lies in a
glare region; 19 of the 84 false alarms of v45's decisions do (F1 0.821 -> 0.838), 8 of the 49 of the multi-view decisions (0.896 -> 0.904).
Thermal-to-EO mapping of the test shots: false colour = the stored mapping (outputs/xmodal/eo_of.npy); gray = fitted here per shot
(thermal mask into EO mask, analysis/mv_hotspot.py: the shot's own best fit and the most frequent fits of all gray shots are refined,
the best is kept; shots below 0.85 mask agreement get no gate).
Files: v48 = v45 + gate; v49 = v47 (multi-view averaging on false colour) + gate.
Outputs: outputs/eo_hint/gate.md, align_test_gray.npy, gate.html (port 8765: /eo_hint/gate.html), submissions/<date>_v48.., v49..
Usage (repo root, env AICUP): python analysis/eo_gate.py
"""
import collections, glob, json, os, sys, time
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck_register as R
import eo_glare_region as GR
import mv_hotspot as MVH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs/eo_hint")
THR = 0.20


def align_gray(stems):
    p = os.path.join(OUT, "align_test_gray.npy")
    if os.path.exists(p):
        return {r[0]: tuple(r[1:]) for r in np.load(p, allow_pickle=True)}
    with Pool(20) as pool:
        free = pool.map(MVH._free, [("test", s) for s in stems], chunksize=4)
    good = [r for r in free if r[1] >= 0.8] or free
    cnt = collections.Counter((round(r[2] / 0.1) * 0.1, round(r[3] / 32) * 32, round(r[4] / 32) * 32) for r in good)
    jobs = [("test", r[0], r[2], r[3], r[4]) for r in free]
    for (a, tx, ty), _ in cnt.most_common(5):
        jobs += [("test", r[0], a, tx, ty) for r in free]
    with Pool(20) as pool:
        loc = pool.map(MVH._local, jobs, chunksize=4)
    best = {}
    for r in loc:
        if r[0] not in best or r[1] > best[r[0]][0]:
            best[r[0]] = r[1:]
    np.save(p, np.array([(s,) + best[s] for s in stems], dtype=object), allow_pickle=True)
    return best


def main():
    from rc_mae import v45_state
    St = v45_state()
    s, sb = St["s"], St["sb"]
    dom, col, is_hs, is_panel, mk = s["dom"], s["colour"], s["is_hs"], s["is_panel"], St["mark"]
    g_te, (rt, st_t, img_t, paths_t, box_t, rof_t) = GR.module_glare("test")
    sidx = {x: i for i, x in enumerate(st_t)}
    meta = json.loads(str(np.load(os.path.join(ROOT, "outputs/crops/IR/test.npz"))["meta"]))
    eo_of = np.load(os.path.join(ROOT, "outputs/xmodal/eo_of.npy")).copy()
    eo_of[~col] = -1
    gray_stems = sorted({os.path.basename(d["key"])[:-4] for d, c in zip(dom, col) if not c})
    al = align_gray(gray_stems)
    for k, (d, c) in enumerate(zip(dom, col)):
        if c:
            continue
        st = os.path.basename(d["key"])[:-4]
        ag, a, tx, ty = al[st]
        if ag < 0.85 or st not in sidx:
            continue
        b = meta[k]["box"]
        pt = (a * (b[0] + b[2]) / 2 + tx, a * (b[1] + b[3]) / 2 + ty)
        if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
            eo_of[k] = R.hit(pt, box_t, rof_t[sidx[st]])
    has = eo_of >= 0
    gl = g_te[np.maximum(eo_of, 0)] * has
    gate = has & (gl >= THR)
    ag = np.array([al[x][0] for x in gray_stems])
    L = ["# EO glare gate on the test set [test, no labels]", "",
         f"Rule: a hotspot becomes a normal panel if at least {THR:.0%} of its EO module lies in a glare region of the EO picture of the same shot.", "",
         f"Thermal-to-EO mapping: gray shots with a mask agreement of at least 0.85: {int((ag >= .85).sum())} of {len(ag)}; thermal panels mapped onto an EO module: gray {int((has & ~col).sum()):,} of {int((~col).sum()):,}, "
         f"false colour {int((has & col).sum()):,} of {int(col.sum()):,}.",
         f"Panels in a glare region: gray {int((gate & ~col).sum())} ({(gate & ~col).sum() / max((has & ~col).sum(), 1):.2%} of the mapped panels), false colour {int((gate & col).sum())} ({(gate & col).sum() / max((has & col).sum(), 1):.2%}).", ""]
    mv = np.load(os.path.join(ROOT, "outputs/plan20_multiview/test_scores.npz"))
    day = time.strftime("%Y%m%d")
    L += ["| file | hotspots before: gray / false colour | removed by the gate: gray (detector / added) | false colour (detector / added) | hotspots after | images touched |", "|---|---|---|---|---|---|"]
    removed_all = {}
    for ver, base_ver, m, name in (("v48", "v45", mk, f"{day}_v48_v45-plus-eo-glare-gate.json"), ("v49", "v47", mv["mark_mv"], f"{day}_v49_v47-plus-eo-glare-gate.json")):
        hot = is_hs | (is_panel & m)
        rem = hot & gate
        sub = St["build"](m & ~gate)                                                    # added marks in a glare region are not made
        nrel = 0
        for k in np.nonzero(rem & is_hs)[0]:                                            # the detector's hotspots in a glare region -> normal panel
            d = dom[k]
            pts = s["v11"][d["key"]][d["idx"]]["points"]
            o = [q for q in sub[d["key"]] if q["points"] == pts]
            assert len(o) == 1 and o[0]["label"] == "hotspot", (d["key"], d["idx"])
            o[0]["label"] = "solar_panel"
            o[0].pop("reason", None)
            nrel += 1
        sb.write(sub, name, os.path.join(ROOT, "outputs", ver))
        n_ = sb.counts(sub)
        removed_all[ver] = np.nonzero(rem)[0]
        L.append(f"| `{name}` ({base_ver} + gate) | {int((hot & ~col).sum())} / {int((hot & col).sum())} | {int((rem & ~col).sum())} ({int((rem & ~col & is_hs).sum())} / {int((rem & ~col & ~is_hs).sum())}) | "
                 f"{int((rem & col).sum())} ({int((rem & col & is_hs).sum())} / {int((rem & col & ~is_hs).sum())}) | {n_['hotspot']:,} | {len({dom[k]['key'] for k in np.nonzero(rem)[0]})} |")
    rem = removed_all["v48"]
    L += ["", "Removed hotspots of v45, by image (share of the EO module in a glare region): "
          + ", ".join(f"{os.path.basename(dom[k]['key'])[5:8]}{' fc' if col[k] else ''}{' det' if is_hs[k] else ''} {gl[k]:.0%}" for k in rem) + ".", "",
          f"The builder reproduces v45 byte for byte without the gate: {St['reproduces_v45']}. Not uploaded.", ""]
    open(os.path.join(OUT, "gate.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    # gallery: EO picture with the glare region and the removed hotspot, next to the thermal picture with the removed box
    os.makedirs(os.path.join(OUT, "gate"), exist_ok=True)
    H = ["<!doctype html><meta charset='utf-8'><title>EO glare gate: removed hotspots</title><style>body{background:#111;color:#ddd;font:14px sans-serif;margin:12px}img{width:100%;display:block}"
         ".g{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}.c{background:#1c1c1c;padding:4px}.t{font-size:12px;padding:3px 0}</style>",
         f"<h2>Hotspots of v45 that the EO glare gate removes ({len(rem)})</h2>",
         "<p>Left half: the EO picture, <b style='color:#ff0'>yellow</b> = glare region, <b style='color:#f55'>red</b> = the EO module under the removed hotspot. Right half: the thermal picture of the same shot, "
         "<b style='color:#f55'>red</b> = the removed hotspot box. Click for full size.</p><div class=g>"]
    by = collections.defaultdict(list)
    for k in rem:
        by[dom[k]["key"]].append(k)
    for key, ks in sorted(by.items()):
        st = os.path.basename(key)[:-4]
        eo = cv2.imread(paths_t[sidx[st]])
        m, _, _ = GR.glare_mask(paths_t[sidx[st]])
        cs, _ = cv2.findContours(cv2.resize(m.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(eo, cs, -1, (0, 255, 255), 4)
        ir = cv2.imread(os.path.join(ROOT, "data", key))
        for k in ks:
            b = box_t[eo_of[k]]
            cv2.rectangle(eo, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (60, 60, 255), 5)
            b = meta[k]["box"]
            cv2.rectangle(ir, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (60, 60, 255), 2)
        a_ = cv2.resize(eo, (960, 540), interpolation=cv2.INTER_AREA)
        b_ = cv2.resize(ir, (675, 540), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(OUT, "gate", st + ".jpg"), np.hstack([a_, b_]), [cv2.IMWRITE_JPEG_QUALITY, 86])
        H.append(f"<div class=c><a href='gate/{st}.jpg' target=_blank><img loading=lazy src='gate/{st}.jpg'></a><div class=t>{st} · {'false colour' if col[ks[0]] else 'gray'} · removed: "
                 + ", ".join(f"{'detector' if is_hs[k] else 'added'} hotspot, {gl[k]:.0%} of the module in glare" for k in ks) + "</div></div>")
    H.append("</div>")
    open(os.path.join(OUT, "gate.html"), "w").write("\n".join(H))


if __name__ == "__main__":
    main()
