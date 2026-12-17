"""Figures 3 - 8 of the final report (CPU only, from cached outputs; no model is trained and no network except Qwen on CPU is run).

  fig3  the four hotspot scores of two training modules (inputs of every model, scores, mean, threshold)
  fig4  EO-IR alignment and the reflection exclusion rule: the three modules of v57 that the rule removes (test images, system output)
  fig5  outlines: detector box + convex hull against the SAM 2 + SAM 3 outlines, with the label-free error area (one EO, one IR test image)
  fig6  success cases, fig7 failure cases: training images, decisions of the leave-one-group-out models
  fig8  the resolution condition of the crack decision: the same module close (labelled crack) and far (labelled normal) + label statistics
  fig9  (supplement) one false-colour test thermal image: original, gray conversion, system output (illustration only, no labels)

Where the cases come from (stated in figures.md too):
  hotspot / crack cases  the ANNOTATED outlines of the training image, class decided by scores of models that never saw the image's group
                         (hotspots: outputs of analysis/nb_build.py::train_side + the v57 rule; cracks: outputs/crack_bench/oof.npz)
  outline cases          detector boxes of the training image (outputs/analysis/detect, official weights) + polygon refinement of v57
Outputs: final_report/report/figs/fig*.png, final_report/report/figs/figures.md; cache in outputs/report_figs/
Usage (repo root, env AICUP): python analysis/report_figs.py [--fig 3 4 5 6 7 8 9]   (cases are chosen in analysis/report_figs_cases.json)
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, collections, csv, glob, json, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "final_report/report/figs")
CACHE = os.path.join(ROOT, "outputs/report_figs")
TTC, TTC_B, TC = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 3   # face 3 = Noto Sans CJK TC
BYPASS = "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。"
SPOT = "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。"
STRIP_THR, VETO, CRACK_THR, FAR = 3.0, 0.2, 0.5, 40
# colours (RGB), the same in every figure
C_HS, C_CK, C_OK, C_GT, C_SAM, C_GLARE, C_BOX = (235, 45, 45), (255, 150, 0), (50, 205, 90), (255, 235, 0), (0, 190, 255), (255, 0, 255), (255, 235, 0)
INK, GREY, C_CUT = (25, 25, 25), (110, 110, 110), (170, 90, 255)
ZH = {"hotspot": "hotspot", "crack": "crack", "solar_panel": "正常 panel"}


# ------------------------------------------------------------------ drawing helpers
def F(size, bold=False):
    return ImageFont.truetype(TTC_B if bold else TTC, size, index=TC)


def wrap(s, font, width):
    """line breaks between CJK characters; a run of Latin letters, digits and . _ % + - stays together"""
    import re
    out, cur = [], ""
    for tok in re.findall(r"[A-Za-z0-9_.%+\-−–/']+|\n|.", s):
        if tok == "\n" or (cur and font.getlength(cur + tok) > width):
            out.append(cur)
            cur = "" if tok in ("\n", " ") else tok
        else:
            cur += tok
    return out + [cur]


def textbox(items, width, size=22, pad=10, gap=6):
    """items: [(text, colour, bold)] -> white image of the given width with the wrapped lines"""
    lines = []
    for t, col, bold in items:
        f = F(size, bold)
        lines += [(ln, col, f) for ln in wrap(t, f, width - 2 * pad)]
    lh = int(size * 1.38)
    im = Image.new("RGB", (width, 2 * pad + lh * len(lines) + gap), "white")
    d = ImageDraw.Draw(im)
    for i, (ln, col, f) in enumerate(lines):
        d.text((pad, pad + i * lh), ln, font=f, fill=col)
    return im


def fit(im, w=None, h=None, nearest=False):
    W, H = im.size
    k = (w / W) if h is None else (h / H) if w is None else min(w / W, h / H)
    return im.resize((max(int(round(W * k)), 1), max(int(round(H * k)), 1)), Image.NEAREST if nearest else Image.LANCZOS)


def hstack(ims, gap=12, bg="white", align="top"):
    H = max(i.size[1] for i in ims)
    out = Image.new("RGB", (sum(i.size[0] for i in ims) + gap * (len(ims) - 1), H), bg)
    x = 0
    for i in ims:
        out.paste(i, (x, 0 if align == "top" else (H - i.size[1]) // 2))
        x += i.size[0] + gap
    return out


def vstack(ims, gap=12, bg="white"):
    W = max(i.size[0] for i in ims)
    out = Image.new("RGB", (W, sum(i.size[1] for i in ims) + gap * (len(ims) - 1)), bg)
    y = 0
    for i in ims:
        out.paste(i, (0, y))
        y += i.size[1] + gap
    return out


def titled(im, title, size=20, bold=False, col=INK):
    f = F(size, bold)
    lines = wrap(title, f, max(im.size[0], 60))
    lh = int(size * 1.35)
    out = Image.new("RGB", (im.size[0], im.size[1] + lh * len(lines) + 4), "white")
    d = ImageDraw.Draw(out)
    for i, ln in enumerate(lines):
        d.text((0, i * lh), ln, font=f, fill=col)
    out.paste(im, (0, lh * len(lines) + 4))
    return out


def rule(width, h=2, col=(200, 200, 200)):
    return Image.new("RGB", (width, h), col)


def pad(im, p=16):
    out = Image.new("RGB", (im.size[0] + 2 * p, im.size[1] + 2 * p), "white")
    out.paste(im, (p, p))
    return out


def poly(d, pts, col, width=3, k=1.0, dash=0):
    p = [(x * k, y * k) for x, y in pts]
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    p = p + [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        if not dash:
            d.line([a, b], fill=col, width=width)
            continue
        L = max(np.hypot(b[0] - a[0], b[1] - a[1]), 1e-6)
        n = int(L // dash) + 1
        for i in range(0, n, 2):
            t0, t1 = i * dash / L, min((i + 1) * dash / L, 1)
            d.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0), (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)], fill=col, width=width)


def legend(entries, size=20):
    """entries: [(colour, text, dashed)] -> one line"""
    f = F(size)
    w = sum(60 + int(f.getlength(t)) + 30 for _, t, _ in entries)
    im = Image.new("RGB", (w, int(size * 1.8)), "white")
    d = ImageDraw.Draw(im)
    x, y = 0, int(size * 0.9)
    for col, t, dash in entries:
        if dash == "fill":
            d.rectangle([x + 4, y - 9, x + 44, y + 9], fill=col)
        else:
            poly(d, [(x + 4, y), (x + 44, y)], col, 5, dash=8 if dash else 0)
        d.text((x + 54, y - size * 0.72), t, font=f, fill=INK)
        x += 60 + int(f.getlength(t)) + 30
    return im


def rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def zoom(im, box, margin=0.6, h=360, w=None):
    """crop of an RGB array around a box (x0, y0, x1, y1) with a margin, resized to height h -> PIL, scale, origin"""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    X0, Y0 = int(max(x0 - margin * bw, 0)), int(max(y0 - margin * bh, 0))
    X1, Y1 = int(min(x1 + margin * bw, im.shape[1])), int(min(y1 + margin * bh, im.shape[0]))
    c = Image.fromarray(im[Y0:Y1, X0:X1])
    k = h / c.size[1]
    if w is not None:
        k = min(k, w / c.size[0])
    c = c.resize((max(int(c.size[0] * k), 1), max(int(c.size[1] * k), 1)), Image.LANCZOS if k < 3 else Image.BICUBIC)
    return c, k, (X0, Y0)


def cmap(a, lo, hi, name="inferno"):
    import matplotlib
    x = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    return Image.fromarray((matplotlib.colormaps[name](x)[:, :, :3] * 255).astype(np.uint8))


def tile(a, size=132, title="", gray=False, lo=None, hi=None, name="inferno"):
    im = Image.fromarray(a).convert("RGB") if gray else cmap(a, a.min() if lo is None else lo, a.max() if hi is None else hi, name)
    im = im.resize((size, size), Image.NEAREST)
    ImageDraw.Draw(im).rectangle([0, 0, size - 1, size - 1], outline=(150, 150, 150))
    return titled(im, title, 16)


def save(im, name):
    os.makedirs(OUT, exist_ok=True)
    im = pad(im, 18)
    if im.size[0] > 2000:
        im = fit(im, w=2000)
    im.save(os.path.join(OUT, name), optimize=True)
    print(name, im.size, flush=True)


def write_md(n, lines):
    os.makedirs(CACHE, exist_ok=True)
    open(os.path.join(CACHE, f"fig{n}.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ data
def label_shapes(mod, stem):
    d = json.load(open(os.path.join(ROOT, f"data/train/{mod}/label/{stem}.json"), encoding="utf-8"))
    return d["shapes"]


def bbox(points):
    p = np.array(points, float)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def tilt_of(mod, stem):
    """median tilt of the annotated modules of a training image against the image axes, degrees in [0, 45]"""
    a = []
    for sh in label_shapes(mod, stem):
        if len(sh["points"]) >= 3:
            t = abs(cv2.minAreaRect(np.array(sh["points"], np.float32))[2]) % 90
            a.append(min(t, 90 - t))
    return float(np.median(a)) if a else 0.0


_ST = {}


def train_state():
    """per annotated thermal module of the training set: the four scores of models that did not see the module's group, and the v57 decision
    (hand-made model with the two EO inputs, four-score mean against the threshold fitted on the other 11 groups, reflection exclusion)"""
    if _ST:
        return _ST
    p = os.path.join(CACHE, "train_state.npz")
    if not os.path.exists(p):
        import nb_build as B
        import tta_eval as E
        T = B.train_side()
        St = T["St"]
        Y, G = T["Y"], St["D"]["g"]
        x4 = (St["R3"] + St["Dt"] + T["JB"] + St["s"]["E4"]) / 4
        p0 = E.transferred(Y, G, x4)[4]
        cap = np.load(os.path.join(ROOT, "outputs/eo_hint/glare2_train.npz"))["box_cap"]
        os.makedirs(CACHE, exist_ok=True)
        np.savez(p, Y=Y, G=G, R3=St["R3"], Dt=St["Dt"], J=T["JB"], E4=St["s"]["E4"], x4=x4, pred=p0 & (cap < VETO), pred0=p0, veto=cap >= VETO, box_cap=cap, XB=T["XB"], stem=St["D"]["stem"])
    z = dict(np.load(p, allow_pickle=True))
    g = np.load(os.path.join(ROOT, "outputs/crops/IR/gt.npz"))
    z["meta"], z["crop"], z["nb"] = json.loads(str(g["meta"])), g["crop"], g["nb"]
    Y, G, x4 = z["Y"].astype(bool), z["G"], z["x4"]
    import tta_eval as E
    z["thr"] = {s: float(E.best_thr(Y[G != s], x4[G != s])) for s in sorted(set(G))}       # the threshold a group gets from the other groups
    z["R3D"] = (z["R3"] + z["Dt"] + z["J"]) / 3
    z["thrR"] = {s: float(E.best_thr(Y[G != s], z["R3"][G != s])) for s in sorted(set(G))}
    z["predR"] = np.array([z["R3"][i] >= z["thrR"][g] for i, g in enumerate(G)])
    tp, fp, fn = int((z["pred"] & Y).sum()), int((z["pred"] & ~Y).sum()), int((~z["pred"] & Y).sum())
    z["summary"] = f"hotspot {int(Y.sum())} 個中找到 {tp} 個、漏報 {fn} 個、誤報 {fp} 個（F1 {2 * tp / (2 * tp + fp + fn):.3f}）"
    _ST.update(z)
    return _ST


def ir_reason(stem, box):
    """label and reason of the annotated thermal shape with this bounding box"""
    for s in label_shapes("IR", stem):
        if np.abs(np.array(bbox(s["points"])) - np.array(box)).max() < 0.6:
            return s["label"], (s.get("reason") or "").strip(), s["points"]
    raise KeyError((stem, box))


def crack_state():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "outputs/crops/EO/index.csv"))) if r["split"] == "train"]
    s = np.load(os.path.join(ROOT, "outputs/crack_bench/oof.npz"))["R native"]
    return rows, s


# ------------------------------------------------------------------ fig 3
def module_block(i, tag):
    import hs_cls
    import hs_crops
    S = train_state()
    m = S["meta"][i]
    stem, box = m["stem"], m["box"]
    lab, reason, pts = ir_reason(stem, box)
    im = rgb(os.path.join(ROOT, "data/train/IR/image", stem + ".jpg"))
    gray = cv2.imread(os.path.join(ROOT, "data/train/IR/image", stem + ".jpg"), cv2.IMREAD_GRAYSCALE)
    c, nb = S["crop"][i], S["nb"][i]
    assert np.array_equal(hs_crops.crop(gray, box, 96), c), "stored crop is not reproduced"
    # whole image with the module
    k = 260 / im.shape[0]
    whole = fit(Image.fromarray(im), h=260)
    d = ImageDraw.Draw(whole)
    poly(d, pts, C_GT, 3, k)
    whole = titled(whole, f"熱影像 {stem}（{m['group']}）", 17)
    _, side = hs_cls.features(c, nb)
    X = S["XB"][i]
    sc = [("ResNet（3 個 random seed 平均）", S["R3"][i]), ("DINOv3 + linear classifier（10 種變換平均）", S["Dt"][i]), ("手工特徵 + logistic regression", S["J"][i]),
          ("鄰近 panel 比較網路（3 個 random seed 平均）", S["E4"][i]), ("四分數平均", S["x4"][i])]
    thr = S["thr"][m["group"]]
    W, bh = 640, 40
    bars = Image.new("RGB", (W, 34 + bh * len(sc) + 8), "white")
    d = ImageDraw.Draw(bars)
    d.text((0, 0), "四個模型的分數", font=F(18, True), fill=INK)
    x0, bw = 350, 235
    for j, (name, v) in enumerate(sc):
        y = 34 + j * bh
        d.text((0, y + 6), name, font=F(16, j == 4), fill=INK)
        d.rectangle([x0, y + 6, x0 + bw, y + 30], outline=(190, 190, 190))
        d.rectangle([x0, y + 6, x0 + bw * float(v), y + 30], fill=(70, 110, 190) if j < 4 else C_HS)
        d.text((x0 + bw + 8, y + 6), f"{v:.3f}", font=F(16, j == 4), fill=INK)
    y = 34 + 4 * bh
    d.line([x0 + bw * thr, y, x0 + bw * thr, y + 36], fill=INK, width=3)
    row_a = hstack([whole, tile(c, 200, "panel 裁切", True), tile(nb, 200, "相鄰 panel 的中位數裁切", True), bars], 18)
    block = titled(row_a, tag, 22, True)
    md = [f"- {tag}：`{stem}`，群組 {m['group']}，panel 外框（標註的外接矩形）{[round(v) for v in box]}，資料列 {i}。標註：{ZH[lab]}；標註根因：「{reason}」。",
          f"  - 分數：ResNet {S['R3'][i]:.3f}、DINOv3 + linear classifier {S['Dt'][i]:.3f}、手工特徵 + logistic regression {S['J'][i]:.3f}、鄰近 panel 比較網路 {S['E4'][i]:.3f}；三分數平均 {S['R3D'][i]:.3f}、四分數平均 {S['x4'][i]:.3f}。",
          f"  - 此群組在 cross-validation 中的門檻（由其餘 11 個群組的四分數平均決定）：{thr:.3f} → 判為 {'hotspot' if S['pred'][i] else '正常 panel'}。",
          f"  - 手工特徵量測值：gap_z {X[0]:.2f}、strip_c_hi_z {X[1]:.2f}、log1p(noise) {X[2]:.2f}、EO 反光區域比例 {X[3]:.2f}、EO 亮度高於其他 panel {X[4]:.2f}；ResNet 輔助數值 {[round(float(v), 3) for v in side]}。"]
    return block, md


def fig3():
    S = train_state()
    a, md_a = module_block(13316, "(a)")
    b, md_b = module_block(23150, "(b)")
    save(vstack([a, rule(a.size[0]), b], 22), "fig3_four_scores.png")
    write_md(3, ["## 圖 3 hotspot 四分數示意（`fig3_four_scores.png`）", "",
                 "兩個訓練 panel，各自列出裁切與四個模型的分數。分數都來自 leave-one-group-out cross-validation：模型訓練時不含該 panel 所屬的群組。", "",
                 *md_a, *md_b, "",
                 "- 「同張影像其他 panel 的中位數裁切」：同一張影像其餘 panel 裁切（最多 30 個）逐像素取中位數（`analysis/hs_crops.py::build`）。",
                 f"- 整體 cross-validation 結果（444 個標註 hotspot，標註外框）：{S['summary']}。正式推論在灰階熱影像使用的門檻：三分數平均 ≥ 0.355 或四分數平均 ≥ 0.268（`outputs/nb2/build_bright_veto.md`）。",
                 "- 資料來源：`outputs/crops/IR/gt.npz`（裁切）、`outputs/ironbow_plan17/resnet/R0d_*`（ResNet）、`outputs/plan16/gt_variants.npz`（DINOv3）、`outputs/domain_representation/`（鄰近 panel 比較網路）、"
                 "`analysis/nb_build.py::train_side`（手工特徵）、`outputs/eo_hint/glare2_train.npz`（框內反光比例）；彙整於 `outputs/report_figs/train_state.npz`。"])


# ------------------------------------------------------------------ fig 4
def carried_state(eb, W=1920, H=1080):
    x0, y0, x1, y1 = eb
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return "完全在 EO 影像範圍外"
    return "部分超出 EO 影像範圍" if (x0 < 0 or y0 < 0 or x1 > W or y1 > H) else "完全在 EO 影像範圍內"


def fig4(train_rows=(24311,), test_stems=("test_270",)):
    import eo_glare2 as G2
    import mv_hotspot as MVH
    import nb_feats as NF
    S = train_state()
    out = os.path.join(ROOT, "outputs/nb2")
    rows, _ = NF.load_rows(out)
    tf = NF.box_tf(rows)
    D = np.load(os.path.join(out, "decisions_bright_veto.npz"))
    B = np.load(os.path.join(out, "box_glare.npz"))
    v57 = json.load(open(glob.glob(os.path.join(ROOT, "submissions/*_v57_*.json"))[0], encoding="utf-8"))
    al = MVH.align_train(sorted(set(S["stem"])), {m["stem"]: m["group"] for m in S["meta"]})

    def block(head, ir_path, eo_path, outlines, b, tfm, vals, was, after):
        a, tx, ty = tfm
        eb = [a * b[0] + tx, a * b[1] + ty, a * b[2] + tx, a * b[3] + ty]
        ir, eo = rgb(ir_path), rgb(eo_path)
        _, m1, _, _ = G2.masks(eo_path)
        gm = cv2.resize(m1.astype(np.uint8), (eo.shape[1], eo.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ov = eo.copy()
        ov[gm] = (0.45 * ov[gm] + 0.55 * np.array(C_GLARE)).astype(np.uint8)
        p_ir = fit(Image.fromarray(ir), h=350)
        d = ImageDraw.Draw(p_ir)
        k = 350 / ir.shape[0]
        for pts, col in outlines:
            poly(d, pts, col, 2, k)
        poly(d, [(b[0], b[1]), (b[2], b[3])], C_BOX, 4, k, dash=10)
        p_eo = fit(Image.fromarray(ov), h=350)
        d = ImageDraw.Draw(p_eo)
        k = 350 / eo.shape[0]
        poly(d, [(eb[0], eb[1]), (eb[2], eb[3])], C_BOX, 4, k, dash=10)
        z, kz, (X0, Y0) = zoom(ov, [max(eb[0], 0), max(eb[1], 0), min(eb[2], eo.shape[1]), min(eb[3], eo.shape[0])], 0.7, 350, 300)
        d = ImageDraw.Draw(z)
        poly(d, [((eb[0] - X0), (eb[1] - Y0)), ((eb[2] - X0), (eb[3] - Y0))], C_BOX, 4, kz, dash=10)
        row = hstack([titled(p_ir, "熱影像", 18), titled(p_eo, "對位後的 EO 影像", 18), titled(z, "EO 放大", 18)], 14)
        return titled(row, head, 22, True), eb

    blocks, md = [], ["## 圖 4 EO–IR 對位與反光排除規則（`fig4_reflection_rule.png`）", "",
                      "把熱影像中的 panel 框以該次拍攝的縮放與平移帶入 EO 影像，計算框內落在反光區域的比例；比例 ≥ 0.2 的灰階熱影像 panel 不判為 hotspot。", ""]
    for i in train_rows:
        m = S["meta"][i]
        stem, b = m["stem"], m["box"]
        ag, a, tx, ty = al[stem]
        idx = np.nonzero(S["stem"] == stem)[0]
        outl = [(ir_reason(stem, S["meta"][j]["box"])[2], C_HS if S["pred"][j] else C_OK) for j in idx]
        vals = dict(r3=S["R3"][i], dt=S["Dt"][i], j=S["J"][i], e4=S["E4"][i], x4=S["x4"][i], thr=S["thr"][m["group"]], cap=S["box_cap"][i])
        im, eb = block(f"(a) 訓練影像 {stem}", os.path.join(ROOT, "data/train/IR/image", stem + ".jpg"), os.path.join(ROOT, "data/train/EO/image", stem + ".jpg"),
                       outl, b, (a, tx, ty), vals, "四分數平均超過門檻（誤報）", "改判為正常 panel，與標註一致")
        blocks.append(im)
        md += [f"- (a) 訓練影像 `{stem}`，群組 {m['group']}（leave-one-group-out cross-validation，此群組不參與訓練），資料列 {i}；標註：{ZH[m['label']]}。熱影像 panel 框 {[round(v) for v in b]}；對位（一致性 {ag:.2f}）縮放 {a:.3f}、平移 ({tx:.1f}, {ty:.1f})；"
               f"帶入 EO 影像後的框 {[round(v) for v in eb]}（{carried_state(eb)}）。",
               f"  - 分數：ResNet {vals['r3']:.3f}、DINOv3 + linear classifier {vals['dt']:.3f}、手工特徵 + logistic regression {vals['j']:.3f}、鄰近 panel 比較網路 {vals['e4']:.3f}；四分數平均 {vals['x4']:.3f} ≥ 門檻 {vals['thr']:.3f}（排除前為誤報）。",
               f"  - 框內反光比例 {vals['cap']:.2f} ≥ {VETO} → 改判為正常 panel。"]
    for st in test_stems:
        i = next(int(k) for k in np.load(os.path.join(out, "veto_rows.npy")) if os.path.basename(rows[int(k)]["key"])[:-4] == st)
        r = rows[i]
        was = "四分數規則判為 hotspot" if D["is_panel"][i] else "偵測器判為 hotspot"
        vals = dict(r3=float(D["r3"][i]), dt=float(D["dt"][i]), j=float(D["j"][i]), e4=float(D["e4"][i]), x4=float(D["x4_new"][i]), thr=0.268, cap=float(B["box_cap"][i]))
        outl = [(o["points"], C_HS if o["label"] == "hotspot" else C_OK) for o in v57[r["key"]]]
        im, eb = block(f"(b) 測試影像 {st}", os.path.join(ROOT, "data", r["key"]), os.path.join(ROOT, "data/test/EO/image", st + ".jpg"), outl, r["box"], tf[st], vals, was, "輸出為正常 panel")
        blocks.append(im)
        md += [f"- (b) 測試影像 `{st}`（`{r['key']}`，資料列 {i}，外框來源：{'SAM 2 + SAM 3 外框' if r['src'] == 'tm' else '偵測器框'}）；無標註，只展示系統輸出。熱影像 panel 框 {[round(v, 1) for v in r['box']]}；"
               f"對位縮放 {tf[st][0]:.3f}、平移 ({tf[st][1]:.1f}, {tf[st][2]:.1f})；帶入 EO 影像後的框 {[round(v) for v in eb]}（{carried_state(eb)}）。",
               f"  - 排除前：{was}。分數：ResNet {vals['r3']:.3f}、DINOv3 + linear classifier {vals['dt']:.3f}、手工特徵 + logistic regression {vals['j']:.3f}、鄰近 panel 比較網路 {vals['e4']:.3f}、四分數平均 {vals['x4']:.3f}。",
               f"  - 框內反光比例 {vals['cap']:.3f} ≥ {VETO} → v57 輸出為正常 panel。"]
    lg = legend([(C_BOX, "被檢查的 panel 框（熱影像與對位後的 EO）", True), (C_GLARE, "EO 反光區域", "fill"), (C_OK, "判為正常 panel", False), (C_HS, "判為 hotspot", False)])
    save(vstack(blocks + [lg], 20), "fig4_reflection_rule.png")
    # every row the rule changed: on training (held-out decisions) and in v57
    rem = np.nonzero(S["pred0"] & S["veto"])[0]
    st_tr = collections.Counter()
    for i in rem:
        m = S["meta"][i]
        ag, a, tx, ty = al[m["stem"]]
        b = m["box"]
        st_tr[carried_state([a * b[0] + tx, a * b[1] + ty, a * b[2] + tx, a * b[3] + ty])] += 1
    md += ["", f"**規則在訓練資料上的效果（leave-one-group-out cross-validation、標註外框）**：排除前判為 hotspot 的 panel 中有 {len(rem)} 個被規則改判，其中標註為 hotspot 的 {int(S['Y'][rem].sum())} 個（即 {len(rem)} 個都是誤報；"
           f"群組：" + "、".join(f"{g} {n}" for g, n in sorted(collections.Counter(S['G'][rem]).items())) + "）。這些 panel 帶入 EO 影像後的框：" + "、".join(f"{k} {v} 個" for k, v in st_tr.items()) + f"。排除後：{S['summary']}。", "",
           "**規則在 v57 改判的三個測試 panel（全部列出；圖中只畫 test_270）**", ""]
    for k in np.load(os.path.join(out, "veto_rows.npy")):
        r = rows[int(k)]
        st = os.path.basename(r["key"])[:-4]
        a, tx, ty = tf[st]
        b = r["box"]
        eb = [a * b[0] + tx, a * b[1] + ty, a * b[2] + tx, a * b[3] + ty]
        md.append(f"- `{st}`（資料列 {int(k)}）：熱影像 panel 框 {[round(v, 1) for v in b]}，對位 ({a:.3f}, {tx:.1f}, {ty:.1f})，帶入 EO 後的框 {[round(v) for v in eb]}：**{carried_state(eb)}**；`box_cap` {float(B['box_cap'][k]):.3f}、`box_std` {float(B['box_std'][k]):.3f}；"
                  f"排除前：{'四分數規則判為 hotspot' if D['is_panel'][k] else '偵測器判為 hotspot'}，四分數平均 {float(D['x4_new'][k]):.3f}。")
    n_out = collections.Counter()
    for k, r in enumerate(rows):
        if r["colour"] or B["box_cap"][k] < VETO:
            continue
        st = os.path.basename(r["key"])[:-4]
        if tf[st] is None:
            continue
        a, tx, ty = tf[st]
        b = r["box"]
        n_out[carried_state([a * b[0] + tx, a * b[1] + ty, a * b[2] + tx, a * b[3] + ty])] += 1
    md += ["", "- **需要如實說明的實作細節**：`test_024` 與 `test_405` 的 panel 框依對位參數帶入後，整個落在 EO 影像上緣之外（y 座標為負）。`analysis/eo_glare2.py::_image` 以 "
           "`slice(max(int(y0 / 4), 0), min(ceil(y1 / 4), 270))` 取框內像素；y1 為負時，Python 的負數索引使這個切片變成「從第 0 列到倒數第 |y1/4| 列」，"
           "所以這兩個 panel 的反光比例實際上是在該 panel 的 x 範圍、幾乎整個影像高度的直條區域上量到的，而不是在帶入的框內。v57 的輸出即依此數值產生（程式重跑結果相同）。"
           "兩張影像的 EO 畫面在對應的直條內確實有陽光反光，但這兩例不符合「框內反光比例」的定義，不宜當作此規則的示例。",
           f"- 測試集灰階熱影像中 `box_cap` ≥ {VETO} 的 panel 共 {sum(n_out.values())} 個，帶入後的框：" + "、".join(f"{k} {v} 個" for k, v in n_out.items()) + "。其中只有上列三個 panel 原本被判為 hotspot，其餘本來就是正常 panel，輸出不受影響。",
           "- 訓練資料的驗證不受此細節影響：被規則改判的訓練 panel，帶入後的框全部在 EO 影像範圍內（見上）。",
           "", "- 反光區域的定義（`analysis/eo_glare2.py::masks`）：EO 影像縮為 480 × 270，取各像素 RGB 最大值並以 σ = 6 的高斯平滑；門檻 = 影像中位數 + max(3 × robust standard deviation, 40)，"
           "且門檻不高於 235、不低於中位數 + 40；保留面積至少 150 像素的連通區域。",
           "- 資料來源：`outputs/report_figs/train_state.npz`、`outputs/eo_hint/glare2_train.npz`、`outputs/plan20_multiview` 或 `outputs/eo_hint` 下的對位快取（`mv_hotspot.align_train`、`eo_gate.align_gray`）、"
           "`outputs/nb2/veto_rows.npy`、`outputs/nb2/box_glare.npz`、`outputs/nb2/decisions_bright_veto.npz`、最終提交檔 v57。"]
    write_md(4, md)


# ------------------------------------------------------------------ fig 5
def error_map(img, objs):
    """the three kinds of area that must be wrong (analysis/tm_outlines.py::error_area, here at 1 x): outline on black, visible in no outline, in two or more outlines"""
    vis = img.max(2) > 8
    cnt = np.zeros(vis.shape, np.uint8)
    for o in objs:
        p = np.array(o["points"], float)
        if len(p) == 2:
            p = np.array([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[1, 0], p[1, 1]], [p[0, 0], p[1, 1]]])
        m = np.zeros(vis.shape, np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        cnt += m
    return ((cnt > 0) & ~vis) | (vis & (cnt == 0)) | (cnt > 1)


def fig5(pick):
    per = json.load(open(os.path.join(ROOT, "outputs/v54/per_image.json")))
    v50 = json.load(open(glob.glob(os.path.join(ROOT, "submissions/*_v50_*.json"))[0], encoding="utf-8"))
    v57 = json.load(open(glob.glob(os.path.join(ROOT, "submissions/*_v57_*.json"))[0], encoding="utf-8"))
    rows, md = [], ["## 圖 5 外框比較與無標註的誤差面積（`fig5_outlines.png`）", "",
                    "同一張測試影像上兩組外框：左為偵測器框經多邊形精修（可見像素的 convex hull）後的外框，右為最終提交檔採用的 SAM 2 + SAM 3 外框。紅色區域為誤差面積。"
                    "測試影像沒有標註；誤差面積只用影像本身計算。", ""]
    for key in pick:
        img = rgb(os.path.join(ROOT, "data", key))
        e = per[key]
        cols = []
        for objs, name, col, ev in ((v50[key], "偵測器框 + 多邊形精修", C_OK, e["e_ours"]), (v57[key], "SAM 2 + SAM 3 外框（最終提交檔）", C_SAM, e["e_new"])):
            er = error_map(img, objs)
            ov = img.copy()
            ov[er] = (0.35 * ov[er] + 0.65 * np.array(C_HS)).astype(np.uint8)
            k = 900 / img.shape[1]
            p = fit(Image.fromarray(ov), w=900)
            d = ImageDraw.Draw(p)
            for o in objs:
                poly(d, o["points"], col, 2, k)
            cols.append(titled(p, f"{name}：{len(objs)} 個外框，誤差面積 {ev:.1%}", 20, True))
        rows.append(titled(hstack(cols, 16), f"{'EO 影像' if '/EO/' in key else '熱影像'} {os.path.basename(key)[:-4]}", 20))
        md += [f"- `{key}`：偵測器框 + 多邊形精修 {len(v50[key])} 個外框，誤差面積 {e['e_ours']:.4f}；SAM 2 + SAM 3 外框 {len(v57[key])} 個，誤差面積 {e['e_new']:.4f}；"
               f"差距 {100 * (e['e_ours'] - e['e_new']):.2f} 個百分點（超過 0.5 個百分點才採用新外框）；逐張選擇結果：{'採用 SAM 2 + SAM 3 外框' if e['used'] else '保留原外框'}。"
               f"配對沿用標籤的外框 {e['swapped']} 個、保留原外框 {e['kept']} 個、移除 {e['dropped']} 個、新增 {e['added']} 個。"]
    lg = legend([(C_OK, "偵測器框 + 多邊形精修", False), (C_SAM, "SAM 2 + SAM 3 外框", False), (C_HS, "誤差面積", "fill")])
    save(vstack(rows + [lg], 18), "fig5_outlines.png")
    used = [v["used"] for v in per.values()]
    gain = np.array([100 * (v["e_ours"] - v["e_new"]) for v in per.values()])
    md.append(f"- 這一對影像是誤差面積下降最多的影像之一（屋頂傾斜，偵測器只能輸出水平的矩形框）。全部影像的下降幅度（百分點）：中位數 {np.median(gain):.2f}、第 90 百分位 {np.quantile(gain, .9):.2f}、最大 {gain.max():.2f}；"
              f"下降超過 0.5 個百分點的影像 {int((gain > 0.5).sum())} 張，上升超過 0.5 個百分點的 {int((gain < -0.5).sum())} 張。")
    md += ["", f"- 誤差面積的定義（`analysis/tm_outlines.py::error_area`，2 倍超取樣）：（外框落在黑色像素的面積 + 不在任何外框內的可見像素 + 被兩個以上外框覆蓋的像素）÷ 可見像素數。可見像素 = RGB 最大值 > 8。",
           f"- 全部 1,392 張測試影像：{sum(used)} 張採用 SAM 2 + SAM 3 外框；誤差面積（各影像平均）原外框 {np.mean([v['e_ours'] for v in per.values()]):.4f}、"
           f"逐張選擇後 {np.mean([v['e_new'] if v['used'] else v['e_ours'] for v in per.values()]):.4f}。",
           "- 圖中紅色區域以原解析度計算，僅供顯示；標題的數值取自 `outputs/v54/per_image.json`。",
           "- 資料來源：`outputs/v54/per_image.json`、`submissions/*_v50_*.json`（原外框）、最終提交檔 v57（選擇後的外框）。"]
    write_md(5, md)


# ------------------------------------------------------------------ cases (fig 6, fig 7)
def outline_train():
    """detector boxes of every training image (official weights, conf 0.25, baseline post-processing) + the polygon refinement of v57; module score per image, class ignored"""
    p = os.path.join(CACHE, "outline_train.json")
    if os.path.exists(p):
        return json.load(open(p))
    from multiprocessing import Pool
    import failure_analysis as fa
    tr = os.path.join(ROOT, "data/train")
    gt = fa.load_gt(tr)
    det = fa.apply(fa.load_pred_raw(os.path.join(ROOT, "outputs/analysis/detect"), tr), {"solar_panel": .25, "hotspot": .25, "crack": .25})
    keys = sorted(k for k in gt if not k.endswith("#size"))
    with Pool(24) as pool:
        res = pool.map(_outline_one, [(k, gt[k], det.get(k, [])) for k in keys], chunksize=8)
    out = dict(zip(keys, res))
    os.makedirs(CACHE, exist_ok=True)
    json.dump(out, open(p, "w"))
    return out


def _outline_one(a):
    from poly_refine import refine
    from tiou import _score_image, to_poly
    cv2.setNumThreads(1)
    k, gts, dets = a
    mod, stem = k.split("/")
    gray = cv2.imread(os.path.join(ROOT, "data/train", mod, "image", stem + ".jpg")).max(2)
    POLY = {"EO": dict(off=0.5, ring=1, clip=True), "IR": dict(off=0.0, ring=1, clip=True)}
    pts = [[[round(x, 1), round(y, 1)] for x, y in refine(gray, o["box"], "hull", **POLY[mod])] for o in dets]
    r, s, _ = _score_image([to_poly(o["points"]) for o in gts], [to_poly(p) for p in pts])
    R, P = sum(r) / max(len(r), 1), sum(s) / max(len(s), 1)
    return dict(n_gt=len(gts), n_pred=len(pts), R=R, P=P, F1=2 * R * P / max(R + P, 1e-9), pred=[dict(label=o["label"], points=p) for o, p in zip(dets, pts)])


def qwen(jobs):
    """jobs: [(target, objs, W, H, mod, paired objs, pW, pH)] -> sentences of the official Qwen2.5-0.5B SFT weights, mode 'snap', on CPU"""
    p = os.path.join(CACHE, "qwen_cases.json")
    sys.path.insert(0, os.path.join(ROOT, "baseline/reason"))
    from common import describe
    prompts = [describe(*j) for j in jobs]
    cache = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    miss = [q for q in prompts if q not in cache]
    if miss:
        import reasoner
        cands = {k: [s for s, _ in v] for k, v in json.load(open(os.path.join(ROOT, "baseline/outputs/sft_data/candidates.json"), encoding="utf-8")).items()}
        tok, model = reasoner.load(os.path.join(ROOT, "baseline/weights/qwen_reason"), device="cpu")
        raw = reasoner.generate(tok, model, miss, bs=4)
        for q, t, j in zip(miss, raw, [j for j, q in zip(jobs, prompts) if q in miss]):
            cache[q] = dict(raw=t, snap=reasoner.snap(t, cands[j[0]["label"]]))
        json.dump(cache, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return [(q, cache[q]) for q in prompts]


def predicted_objs(stem, far=True):
    """annotated outlines of a training pair with the labels the held-out models give -> (EO objs, IR objs) in the format of baseline/reason/common.py
    (far=False: the crack classifier without the resolution condition)"""
    S = train_state()
    rows, cs = crack_state()
    ir = [dict(label="hotspot" if S["pred"][i] else "solar_panel", box=tuple(S["meta"][i]["box"])) for i in np.nonzero(S["stem"] == stem)[0]]
    eo = [dict(label="crack" if (cs[i] >= CRACK_THR and (int(r["n_modules"]) <= FAR or not far)) else "solar_panel", box=tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1")))
          for i, r in enumerate(rows) if r["stem"] == stem]
    return eo, ir


def case_row(tag, title, img, objs, focus, out="", zoom_margin=0.6, H=300, W=1300, mid_title="預測與標註"):
    """objs: [(points, colour, width, dash)], drawn on the middle picture and on the zoom; focus: box to enlarge.
    Only the pictures and one line with what the system puts out (class and reason sentence): the reading of the case is in the report text."""
    H = int(min(H, (W - 330 - 20) / (2 * img.shape[1] / img.shape[0])))
    orig = fit(Image.fromarray(img), h=H)
    k = H / img.shape[0]
    mid = orig.copy()
    d = ImageDraw.Draw(mid)
    for pts, col, w, dash in objs:
        poly(d, pts, col, w, k, dash)
    z, kz, (X0, Y0) = zoom(img, focus, zoom_margin, H, 330)
    d = ImageDraw.Draw(z)
    for pts, col, w, dash in objs:
        q = [(x - X0, y - Y0) for x, y in (pts if len(pts) > 2 else [(pts[0][0], pts[0][1]), (pts[1][0], pts[0][1]), (pts[1][0], pts[1][1]), (pts[0][0], pts[1][1])])]
        poly(d, q, col, max(w, 3), kz, dash)
    left = hstack([titled(orig, "原始影像", 17), titled(mid, mid_title, 17), titled(z, "放大", 17)], 10)
    if out:
        left = vstack([left, textbox([(out, INK, False)], W, 19, 2, 0)], 2)
    return titled(left, f"{tag} {title}", 22, True)


def hotspot_case(tag, title, i, extra="", mode="final"):
    """mode 'final': the decision of the final rule; 'resnet': the ResNet-18 classifiers alone, threshold from the other groups"""
    S = train_state()
    m = S["meta"][i]
    stem, box, grp = m["stem"], m["box"], m["group"]
    P = S["pred"] if mode == "final" else S["predR"]
    img = rgb(os.path.join(ROOT, "data/train/IR/image", stem + ".jpg"))
    idx = np.nonzero(S["stem"] == stem)[0]
    objs = []
    for j in idx:                                                          # predicted class on the annotated outline
        _, _, pts = ir_reason(stem, S["meta"][j]["box"])
        objs.append((pts, C_HS if P[j] else C_OK, 4 if P[j] else 2, 0))
    for j in idx:                                                          # annotated hotspots on top, dashed
        if S["Y"][j]:
            objs.append((ir_reason(stem, S["meta"][j]["box"])[2], C_GT, 3, 9))
    lab, reason, _ = ir_reason(stem, box)
    pred = bool(P[i])
    sz = float(S["XB"][i, 1])
    sent = (BYPASS if sz >= STRIP_THR else SPOT) if pred else ""
    thr = S["thr"][grp]
    out = f"輸出：hotspot，根因文字「{sent}」" if pred else "輸出：正常 panel（沒有根因文字）"
    n_p, n_y = int(P[idx].sum()), int(S["Y"][idx].sum())
    md = [f"- {tag} {title}：熱影像 `data/train/IR/image/{stem}.jpg`，群組 {grp}，panel 外框 {[round(v) for v in box]}（資料列 {i}）；影像中標註 panel {len(idx)} 個，其中標註 hotspot {n_y} 個、預測 hotspot {n_p} 個"
          + ("" if mode == "final" else "（只用 ResNet-18 分類器）") + "。",
          f"  - 標註：{ZH[lab]}" + (f"；標註根因：「{reason}」" if reason else "") + f"。預測：{'hotspot' if pred else '正常 panel'}。影像中標註 panel 的傾斜角（中位數）{tilt_of('IR', stem):.0f} 度；分數在標註外框的外接矩形裁切上計算。",
          f"  - 分數：ResNet {S['R3'][i]:.3f}、DINOv3 + linear classifier {S['Dt'][i]:.3f}、手工特徵 + logistic regression {S['J'][i]:.3f}、鄰近 panel 比較網路 {S['E4'][i]:.3f}；四分數平均 {S['x4'][i]:.3f}，門檻（其餘 11 個群組）{thr:.3f}；"
          f"三分數平均 {S['R3D'][i]:.3f}。最終規則的判定：{'hotspot' if S['pred'][i] else '正常 panel'}；只用 ResNet-18（門檻 {S['thrR'][grp]:.4f}，由其餘 11 個群組決定）的判定：{'hotspot' if S['predR'][i] else '正常 panel'}。",
          f"  - 量測值：gap_z {S['XB'][i, 0]:.2f}、條狀發熱 z {sz:.2f}、log1p(noise) {S['XB'][i, 2]:.2f}、EO 反光區域比例 {S['XB'][i, 3]:.2f}、EO 亮度高於其他 panel {S['XB'][i, 4]:.2f}、框內反光比例 {S['box_cap'][i]:.2f}。"
          + (f" 預測根因（量測規則）：「{sent}」。" if pred else "")]
    if mode != "final":
        Y, G = S["Y"].astype(bool), S["G"]
        md.append("  - 只用 ResNet-18 分類器（3 個 random seed 平均，leave-one-group-out cross-validation，門檻由其餘 11 個群組決定）各群組找到的 hotspot："
                  + "、".join(f"{g} {int((S['predR'] & Y & (G == g)).sum())} / {int((Y & (G == g)).sum())}" for g in sorted(set(G[Y]))) + f"；誤報 {int((S['predR'] & ~Y).sum()):,} 個（其中此群組 {int((S['predR'] & ~Y & (G == grp)).sum())} 個）。"
                  f"此影像：ResNet-18 判為 hotspot 的 panel {n_p} 個；最終規則判為 hotspot 的 {int(S['pred'][idx].sum())} 個。")
    if extra:
        md.append(f"  - 觀察：{extra}")
    return case_row(tag, title, img, objs, box, out), md


def crack_case(tag, title, i, extra="", mode="final"):
    """mode 'final': classifier and resolution condition; 'nores': the classifier on every image, without the resolution condition"""
    rows, cs = crack_state()
    r = rows[i]
    stem, grp = r["stem"], r["group"]
    img = rgb(os.path.join(ROOT, "data/train/EO/image", stem + ".jpg"))
    idx = [j for j, q in enumerate(rows) if q["stem"] == stem]
    shapes = label_shapes("EO", stem)
    assert len(shapes) == len(idx)
    nmod = len(idx)
    is_ck = lambda j: cs[j] >= CRACK_THR and (nmod <= FAR or mode == "nores")
    objs = [(shapes[int(rows[j]["idx"])]["points"], C_CK if is_ck(j) else C_OK, 4 if is_ck(j) else 2, 0) for j in idx]
    objs += [(shapes[int(rows[j]["idx"])]["points"], C_GT, 3, 12) for j in idx if rows[j]["label"] == "crack"]
    sh = shapes[int(r["idx"])]
    box = [float(r[k]) for k in ("x0", "y0", "x1", "y1")]
    pred = bool(is_ck(i))
    reason = (sh.get("reason") or "").strip()
    out = "輸出：正常 panel（沒有根因文字）"
    md = [f"- {tag} {title}：EO 影像 `data/train/EO/image/{stem}.jpg`，群組 {grp}，panel 外框 {[round(v) for v in box]}（`outputs/crops/EO/index.csv` 訓練列 {i}）；影像中標註 panel {nmod} 個，panel 邊長約 {float(r['scale_px']):.0f} 像素，"
          f"標註 crack {sum(rows[j]['label'] == 'crack' for j in idx)} 個、預測 crack {sum(bool(is_ck(j)) for j in idx)} 個" + ("（不套用解析度條件）" if mode == "nores" else "") + "。",
          f"  - 標註：{ZH[r['label']]}" + (f"；標註根因：「{reason}」" if reason else "") + f"。預測：{'crack' if pred else '正常 panel'}；crack 分類器（ResNet-18，leave-one-group-out cross-validation，3 個 random seed 平均，原尺寸裁切）分數 {cs[i]:.3f}，門檻 {CRACK_THR}。"]
    if pred:
        eo, ir = predicted_objs(stem, far=mode != "nores")
        tgt = next(o for o in eo if np.abs(np.array(o["box"]) - np.array(box)).max() < 0.6)
        H, W = img.shape[:2]
        (q, a), = qwen([(tgt, eo, W, H, "EO", ir, 640, 512)])
        out = f"輸出：crack，根因文字「{a['snap']}」"
        md += [f"  - 預測根因文字（官方 Qwen2.5-0.5B 微調權重，greedy decoding，於 CPU 執行；自由生成：「{a['raw']}」；對齊訓練集句子後：「{a['snap']}」）。",
               "  - 提示詞（`baseline/reason/common.py::describe`，同張影像與同編號熱影像的物件用標註外框＋cross-validation 的預測類別）：", "",
               "    ```", *["    " + ln for ln in q.split("\n")], "    ```"]
    if mode == "nores":
        ck = np.array([q["label"] == "crack" for q in rows])
        nm = np.array([int(q["n_modules"]) for q in rows])
        fp = ~ck & (cs >= CRACK_THR)
        md.append(f"  - 不套用解析度條件時，cross-validation 的 crack 分類器在正常 panel 上分數 ≥ {CRACK_THR} 的共 {int(fp.sum())} 個，分布在 {len({rows[j]['stem'] for j in np.nonzero(fp)[0]})} 張影像"
                  f"（群組：" + "、".join(f"{g} {n}" for g, n in sorted(collections.Counter(rows[j]['group'] for j in np.nonzero(fp)[0]).items())) + f"）；其中位於 panel 數超過 {FAR} 的影像者 {int((fp & (nm > FAR)).sum())} 個，"
                  f"這些 panel 的邊長中位數 {np.median([float(rows[j]['scale_px']) for j in np.nonzero(fp)[0]]):.0f} 像素；有 crack 標註的 panel 邊長中位數 {np.median([float(rows[j]['scale_px']) for j in np.nonzero(ck)[0]]):.0f} 像素。")
    if extra:
        md.append(f"  - 觀察：{extra}")
    return case_row(tag, title, img, objs, box, out, 0.35 if mode == "final" else 1.2), md


def outline_case(tag, title, key, extra=""):
    O = outline_train()
    e = O[key]
    mod, stem = key.split("/")
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data/supplement/train_groups.csv")))}[stem]
    img = rgb(os.path.join(ROOT, "data/train", mod, "image", stem + ".jpg"))
    shapes = label_shapes(mod, stem)
    objs = [(s["points"], C_GT, 3, 10) for s in shapes] + [(o["points"], C_SAM, 2, 0) for o in e["pred"]]
    # focus: the annotated module with the lowest overlap with any prediction
    from tiou import to_poly
    P = [to_poly(o["points"]) for o in e["pred"]]
    worst, wb = 2.0, None
    for s in shapes:
        g = to_poly(s["points"])
        if g is None:
            continue
        best = max([g.intersection(p).area / g.union(p).area for p in P if p is not None] or [0.0])
        if best < worst:
            worst, wb = best, bbox(s["points"])
    md = [f"- {tag} {title}：`data/train/{mod}/image/{stem}.jpg`，群組 {grp}；標註 panel {e['n_gt']} 個，預測外框 {e['n_pred']} 個；影像層級的外框分數（官方 TIoU 的召回、精確，類別全部視為 panel）"
          f"R {e['R']:.4f}、P {e['P']:.4f}、F1 {e['F1']:.4f}；標註 panel 的傾斜角（中位數）{tilt_of(mod, stem):.0f} 度；放大的標註 panel 外框 {[round(v) for v in wb]}，與預測的最大 IoU {worst:.3f}。"]
    if extra:
        md.append(f"  - 觀察：{extra}")
    return case_row(tag, title, img, objs, wb, "輸出：全部為正常 panel（沒有根因文字）", 0.9, mid_title="預測外框與標註"), md


def cap_case(tag, title, key, extra=""):
    """a false-colour test image (no labels): the file with at most 2 hotspots per false-colour image (v61) against the file it was built on (v60)"""
    v60 = json.load(open(glob.glob(os.path.join(ROOT, "submissions/*_v60_*.json"))[0], encoding="utf-8"))
    v61 = json.load(open(glob.glob(os.path.join(ROOT, "submissions/*_v61_*.json"))[0], encoding="utf-8"))
    img = rgb(os.path.join(ROOT, "data", key))
    kp = lambda o: tuple(round(v, 1) for q in o["points"] for v in q)
    kept = {kp(o) for o in v61[key] if o["label"] == "hotspot"}
    hs60 = [o for o in v60[key] if o["label"] == "hotspot"]
    gone = [o for o in hs60 if kp(o) not in kept]
    keep = [o for o in v61[key] if o["label"] == "hotspot"]
    objs = [(o["points"], C_OK, 1, 0) for o in v61[key] if o["label"] != "hotspot" and kp(o) not in {kp(g) for g in gone}]
    objs += [(o["points"], C_CUT, 3, 8) for o in gone] + [(o["points"], C_HS, 4, 0) for o in keep]
    xs, ys = [x for o in hs60 for x, _ in o["points"]], [y for o in hs60 for _, y in o["points"]]
    n = lambda v: sum(o["label"] == "hotspot" for k in v for o in v[k])
    ch = [k for k in v60 if sum(o["label"] == "hotspot" for o in v60[k]) != sum(o["label"] == "hotspot" for o in v61[k])]
    per = np.array([sum(o["label"] == "hotspot" for o in v60[k]) for k in ch])
    out = f"輸出：hotspot {len(keep)} 個，根因文字" + "、".join(f"「{r}」" for r in dict.fromkeys(o["reason"] for o in keep))
    md = [f"- {tag} {title}：測試熱影像 `{key}`（偽彩色，無標註）。加入上限前（v60）此影像有 hotspot {len(hs60)} 個；加入「每張偽彩色影像最多 2 個 hotspot」後（v61）保留 {len(keep)} 個、移除 {len(gone)} 個。",
          f"  - 全部測試影像：hotspot 由 {n(v60):,} 個減為 {n(v61):,} 個；受影響的影像 {len(ch)} 張，這些影像加入上限前的 hotspot 數中位數 {np.median(per):.0f} 個、最多 {int(per.max())} 個。",
          "  - Public 成績（`submissions/README.md`）：v60 0.8607775（hotspot 0.50026）→ v61 0.8252217（hotspot 0.34770）。測試影像沒有標註，這個做法的對錯只能由 Public 成績判斷。",
          "  - 保留的 hotspot 的根因文字：" + "；".join(f"「{o['reason']}」" for o in keep) + "。"]
    if extra:
        md.append(f"  - 觀察：{extra}")
    return case_row(tag, title, img, objs, (min(xs), min(ys), max(xs), max(ys)), out, 0.15, mid_title="此做法的輸出"), md


CASE_NOTE = ["- **案例的來源（請如實寫進報告）**：訓練影像上沒有完整推論流程的預測，所以",
             "  - hotspot 與 crack 案例使用**標註外框**，類別由**leave-one-group-out cross-validation**的模型決定（該影像所屬群組不參與訓練）。hotspot：四個分數（`outputs/report_figs/train_state.npz`）＋ v57 的規則"
             "（四分數平均 ≥ 其餘 11 個群組決定的門檻；框內反光比例 ≥ 0.2 則改判為正常 panel）。crack：`outputs/crack_bench/oof.npz` 的 `R native`（ResNet-18、3 個 random seed 平均、原尺寸裁切），門檻 0.5，"
             "並套用解析度條件（影像 panel 數 > 40 不做 crack 判定）。正式推論使用的 crack 分類器是以全部群組訓練的同架構模型（`outputs/crack_cls/resnet18_foldall.pt`），無法在訓練影像上做公平評估。",
             "  - hotspot 的預測根因文字由量測規則產生（條狀發熱 z ≥ 3 →「旁路二極體」句，否則「隱裂或電性異常」句），與 v57 中由量測規則決定文字的 hotspot（673 個，全部 hotspot 1,039 個；其餘 366 個的文字來自 Qwen2.5-0.5B）所用的方式相同；"
             "crack 的預測根因文字由官方 Qwen2.5-0.5B 微調權重於 CPU 產生（該權重由主辦單位以訓練標註微調，這些訓練影像可能在其訓練資料內）。",
             "  - 外框案例使用 PRB-FPN 官方權重在訓練影像上的偵測框（信心門檻 0.25、官方後處理）＋ v57 的多邊形精修（`analysis/poly_refine.py`，EO 位移 0.5、熱影像位移 0）；"
             "未套用重疊框清理與 SAM 2 + SAM 3 外框。官方偵測器權重是以這些訓練影像訓練的，所以外框分數偏樂觀。",
             "- 顏色：紅 = 預測 hotspot、橘 = 預測 crack、綠 = 預測正常 panel、黃色虛線 = 標註（hotspot、crack；外框案例中為全部標註 panel）、藍 = 外框案例的預測外框、紫色虛線 = 被上限移除的 hotspot。"]
KINDS = dict(hotspot=hotspot_case, crack=crack_case, outline=outline_case, hotspot_resnet=lambda *a: hotspot_case(*a, mode="resnet"), crack_nores=lambda *a: crack_case(*a, mode="nores"), cap=cap_case)


def case_legend(kinds):
    e = [(C_HS, "預測 hotspot", False), (C_CK, "預測 crack", False), (C_OK, "預測正常 panel", False), (C_GT, "標註", True)]
    if "outline" in kinds:
        e.append((C_SAM, "預測外框（外框案例）", False))
    if "cap" in kinds:
        e.append((C_CUT, "被上限移除的 hotspot", True))
    return legend(e)


def case_fig(n, name, head, cfg):
    rows, md = [], list(head)
    for kind, tag, title, key, extra in cfg:
        im, m = KINDS[kind](tag, title, key, extra)
        rows.append(im)
        md += m
    leg = case_legend({c[0] for c in cfg})
    save(vstack(rows + [leg], 16), name)
    for k, im in enumerate(rows):                 # one file per case: the report places each case next to its own paragraph
        save(vstack([im, leg], 10) if k == 0 else im, name.replace(".png", f"_{'abcdefgh'[k]}.png"))
    write_md(n, md)


def fig6(cfg):
    S = train_state()
    case_fig(6, "fig6_success_cases.png", ["## 成功案例（`fig6_success_cases.png`）", "", *CASE_NOTE, "", f"- hotspot 的整體 cross-validation 結果：{S['summary']}。", ""], cfg)


def fig7(attempts, errors):
    S = train_state()
    Y, pred, G = S["Y"].astype(bool), S["pred"], S["G"]
    fa = collections.Counter(G[pred & ~Y])
    fn = collections.Counter(G[~pred & Y])
    rows_, cs = crack_state()
    ck = np.array([r["label"] == "crack" for r in rows_])
    cg = np.array([r["group"] for r in rows_])
    nm = np.array([int(r["n_modules"]) for r in rows_])
    case_fig(7, "fig7_failed_attempts.png", ["## 失敗案例：嘗試過但失敗的做法（`fig7_failed_attempts.png`）", "", "每一列是一個嘗試過的做法在一張影像上的輸出。案例來源與顏色同成功案例；(d) 是測試影像，沒有標註。", ""], attempts)
    case_fig(11, "fig11_final_errors.png", ["## 最終系統仍然出錯的例子（`fig11_final_errors.png`）", "", "案例來源與顏色同成功案例。", "",
             "- hotspot（leave-one-group-out cross-validation、標註外框）誤報的群組分布：" + "、".join(f"{g} {n}" for g, n in sorted(fa.items())) + "；漏報的群組分布：" + "、".join(f"{g} {n}" for g, n in sorted(fn.items())) + "。",
             "- crack 分類器（leave-one-group-out cross-validation，門檻 0.5）找到的標註 crack：" + "、".join(f"{g} {int((ck & (cg == g) & (cs >= .5)).sum())} / {int((ck & (cg == g)).sum())}" for g in ("G01", "G04", "G07"))
             + f"；正常 panel 分數 ≥ 0.5：{int((~ck & (cs >= .5)).sum())} 個，其中 {int((~ck & (cs >= .5) & (nm > FAR)).sum())} 個在 panel 數超過 {FAR} 的影像（解析度條件會排除），{int((~ck & (cs >= .5) & (nm <= FAR)).sum())} 個在其餘影像。", ""], errors)


# ------------------------------------------------------------------ fig 8
def label_stats():
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data/supplement/train_groups.csv")))}
    R = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data/train/EO/label/*.json"))):
        c = collections.Counter(s["label"] for s in json.load(open(f, encoding="utf-8"))["shapes"])
        R.append((os.path.basename(f)[:-5], grp[os.path.basename(f)[:-5]], sum(c.values()), c.get("crack", 0)))
    return R


def fig8(near, far):
    rows, cs = crack_state()
    R = label_stats()
    n = np.array([r[2] for r in R])
    ck = np.array([r[3] for r in R])
    panels = []
    md_c = []
    for i, name, tag in ((near, "近距離影像", "(a)"), (far, "遠距離影像", "(b)")):
        r = rows[i]
        stem = r["stem"]
        img = rgb(os.path.join(ROOT, "data/train/EO/image", stem + ".jpg"))
        shapes = label_shapes("EO", stem)
        sh = shapes[int(r["idx"])]
        box = [float(r[k]) for k in ("x0", "y0", "x1", "y1")]
        whole = fit(Image.fromarray(img), w=460)
        d = ImageDraw.Draw(whole)
        poly(d, sh["points"], C_GT, 4, 460 / img.shape[1])
        z, kz, (X0, Y0) = zoom(img, box, 0.25, whole.size[1], 220)
        cap = f"{tag} {name} {stem}"
        panels.append(titled(hstack([whole, titled(z, "放大", 17)], 10), cap, 20, True))
        md_c.append(f"- {name}：`data/train/EO/image/{stem}.jpg`，群組 {r['group']}，影像中標註 panel {len(shapes)} 個；圖中 panel 外框 {[round(v) for v in box]}，邊長（面積平方根）約 {float(r['scale_px']):.0f} 像素；"
                    f"標註：{ZH[r['label']]}" + (f"（標註根因：「{(sh.get('reason') or '').strip()}」）" if sh.get("reason") else "") + f"；crack 分類器（leave-one-group-out cross-validation）分數 {cs[i]:.3f}。")
    # chart: training EO images and crack labels by the number of modules in the image
    bins = [(1, 10), (11, 20), (21, 40), (41, 10 ** 6)]
    names = ["1–10", "11–20", "21–40", "超過 40"]
    cnt_i = [int(((n >= a) & (n <= b)).sum()) for a, b in bins]
    cnt_w = [int(((n >= a) & (n <= b) & (ck > 0)).sum()) for a, b in bins]
    cnt_c = [int(ck[(n >= a) & (n <= b)].sum()) for a, b in bins]
    W, Hc = 1400, 320
    ch = Image.new("RGB", (W, Hc), "white")
    d = ImageDraw.Draw(ch)
    d.text((0, 0), "(c) 訓練集 EO 影像依影像中的 panel 數分組", font=F(20, True), fill=INK)
    base, top, mx = Hc - 60, 60, max(cnt_i + cnt_c)
    d.line([60, base, W - 20, base], fill=INK, width=2)
    for j, nm_ in enumerate(names):
        x = 110 + j * 330
        for k, (v, col) in enumerate(((cnt_i[j], (120, 120, 120)), (cnt_c[j], C_CK))):
            h = (base - top) * v / mx
            d.rectangle([x + k * 90, base - h, x + k * 90 + 70, base], fill=col)
            d.text((x + k * 90 + 35 - F(18).getlength(str(v)) / 2, base - h - 26), str(v), font=F(18), fill=INK)
        d.text((x + 80 - F(18).getlength(nm_ + " 個 panel") / 2, base + 8), nm_ + " 個 panel", font=F(18), fill=INK)
    lg = legend([((120, 120, 120), "影像張數", "fill"), (C_CK, "crack 標註數", "fill"), (C_GT, "圖中標示的 panel", False)])
    save(vstack([hstack(panels, 24), rule(100, 1, (255, 255, 255)), ch, lg], 18), "fig8_resolution_condition.png")
    far_g = collections.Counter(r[1] for r in R if r[2] > FAR)
    m = n[ck > 0]
    write_md(8, ["## 圖 8 crack 判定的解析度條件（`fig8_resolution_condition.png`）", "",
                 "上：同一片實體 panel 在兩種拍攝距離的訓練影像中的標註。下：訓練集 EO 影像依影像中的 panel 數分組後的影像張數與 crack 標註數。", "",
                 *md_c,
                 "- 兩張影像中是同一片實體 panel 的依據：panel 上三處白色痕跡的位置相同、panel 在屋頂陣列中的位置相同；這是人工比對訓練影像得到的（`doc/crack_report_2026-11-30.md` 第 3.5 節，"
                 "`outputs/crack_bench/sheet_same_module_G01.jpg`、`sheet_same_module_G02_test.jpg`），兩張影像的距離差太大，無法用影像對位自動連結。",
                 "", "**訓練標註的統計（本腳本重新計算，`label_stats()`：逐一讀取 `data/train/EO/label/*.json`，以每張影像的標註物件總數作為 panel 數）**", "",
                 f"- 訓練 EO 影像 {len(R):,} 張、標註物件 {int(n.sum()):,} 個、crack 標註 {int(ck.sum())} 個，分布在 {int((ck > 0).sum())} 張影像。",
                 f"- panel 數超過 {FAR} 的影像：{int((n > FAR).sum())} 張（群組分布：" + "、".join(f"{g} {v}" for g, v in sorted(far_g.items())) + f"）；其中 crack 標註 {int(ck[n > FAR].sum())} 個。",
                 f"- 有 crack 標註的 {int((ck > 0).sum())} 張影像，panel 數最小 {int(m.min())}、中位數 {np.median(m):.0f}、最大 {int(m.max())}；各 panel 數的影像張數：" + "、".join(f"{k} 個 panel {v} 張" for k, v in sorted(collections.Counter(m.tolist()).items())) + "。",
                 "- 分組統計（影像張數／有 crack 標註的影像張數／crack 標註數）：" + "；".join(f"{nm_} 個 panel：{a}／{b}／{c}" for nm_, a, b, c in zip(names, cnt_i, cnt_w, cnt_c)) + "。",
                 "- crack 標註的群組分布：" + "、".join(f"{g} {sum(r[3] for r in R if r[1] == g)} 個（{sum(1 for r in R if r[1] == g and r[3] > 0)} 張影像）" for g in sorted({r[1] for r in R if r[3] > 0})) + "。",
                 f"- leave-one-group-out cross-validation 的 crack 分類器在正常 panel 上分數 ≥ 0.5 的有 {int((np.array([r['label'] != 'crack' for r in rows]) & (cs >= .5)).sum())} 個，"
                 f"其中 {int((np.array([r['label'] != 'crack' and int(r['n_modules']) > FAR for r in rows]) & (cs >= .5)).sum())} 個位於 panel 數超過 {FAR} 的影像（`outputs/crack_bench/oof.npz` 的 `R native`）。",
                 "- 推論時的條件（`analysis/rc_mae.py::v45_state`、`analysis/cand_crack.py --min-frames 2`）：測試 EO 影像偵測到的 panel 數超過 40 時，該影像不輸出 crack；v57 因此有 4 個 crack 框改為正常 panel（test_046、201、317、562）。"])


# ------------------------------------------------------------------ fig 9 (illustration, no labels)
def fig9(key):
    import nb_feats as NF
    sys.path.insert(0, os.path.join(ROOT, "baseline/tools"))
    out = os.path.join(ROOT, "outputs/nb2")
    rows, _ = NF.load_rows(out)
    D = np.load(os.path.join(out, "decisions_bright_veto.npz"))
    v57 = json.load(open(glob.glob(os.path.join(ROOT, "submissions/*_v57_*.json"))[0], encoding="utf-8"))
    col, mark, dead, isp, x4 = D["col"], D["mark"], D["dead"], D["is_panel"], D["x4_new"]
    fc = col & isp & ~dead
    cut = float(x4[fc & mark].min())
    img = rgb(os.path.join(ROOT, "data", key))
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)
    pw = (1400 - 2 * 12) // 3                     # 1400 px wide: shown at the text width without turning the page
    k = pw / img.shape[1]
    p0 = fit(Image.fromarray(img), w=pw)
    p1 = fit(Image.fromarray(gray).convert("RGB"), w=pw)
    p2 = p1.copy()
    d = ImageDraw.Draw(p2)
    hs = [o for o in v57[key] if o["label"] == "hotspot"]
    for o in v57[key]:
        if o["label"] != "hotspot":
            poly(d, o["points"], C_OK, 2, k)
    for o in hs:
        poly(d, o["points"], C_HS, 4, k)
    idx = [i for i, r in enumerate(rows) if r["key"] == key and not dead[i]]
    top = sorted(idx, key=lambda i: -x4[i])[:6]
    lg = legend([(C_HS, "系統輸出的 hotspot", False), (C_OK, "系統輸出的 panel", False)])
    save(vstack([hstack([titled(p0, "(a) 原始偽彩色熱影像", 18), titled(p1, "(b) 轉為灰階", 18), titled(p2, "(c) 系統輸出", 18)], 12), lg], 14), "fig9_false_colour_example.png")
    write_md(9, ["## 圖 9（補充）偽彩色測試熱影像的處理示例（`fig9_false_colour_example.png`）", "",
                 "測試影像沒有標註，此圖只說明處理流程與系統輸出，不能當作成功或失敗案例。", "",
                 f"- 影像 `{key}`；v57 輸出 panel {len(v57[key]) - len(hs)} 個、hotspot {len(hs)} 個。",
                 f"- 全部偽彩色熱影像中依排名判為 hotspot 的 panel {int((fc & mark).sum())} 個，其中四分數平均最低者 {cut:.4f}；未入選的 panel 中最高者 {float(x4[fc & ~mark].max()):.4f}。",
                 "- 此影像各 panel 的四分數平均（由高到低前 6 個）：" + "、".join(f"{x4[i]:.3f}（{'偵測器 hotspot' if D['is_hs'][i] else ('依排名判為 hotspot' if mark[i] else '正常 panel')}）" for i in top) + "。",
                 *[f"- hotspot 的根因文字：「{o['reason']}」" for o in hs],
                 "- 灰階轉換：`cv2.COLOR_BGR2GRAY`（0.299 R + 0.587 G + 0.114 B）。資料來源：`outputs/nb2/decisions_bright_veto.npz`、`outputs/nb2/rows_ir.json`、最終提交檔 v57。"])


def fig10(cases):
    """what the final file holds for test images (no labels there, so no verdict): original | all outlines | enlarged defects, reasons below"""
    v57 = json.load(open(glob.glob(os.path.join(ROOT, "submissions/*_v57_*.json"))[0], encoding="utf-8"))
    rows, md = [], ["## 圖 10 系統在測試影像上的實際輸出（`fig10_test_output.png`）", "",
                    "測試影像沒有標註，此圖只呈現最終提交檔對該影像的內容（外框、類別、根因文字），不判定對錯。", ""]
    for tag, title, key, pick in cases:                       # pick: numbers of the defects to enlarge ([] = all)
        img, objs = rgb(os.path.join(ROOT, "data", key)), v57[key]
        bad = [o for o in objs if o["label"] != "solar_panel"]
        near = [o for n, o in enumerate(bad, 1) if not pick or n in pick]
        H, W = 320, 1300
        H = int(min(H, (W - 330 - 20) / (2 * img.shape[1] / img.shape[0])))
        orig = fit(Image.fromarray(img), h=H)
        k = H / img.shape[0]
        mid = orig.copy()
        d = ImageDraw.Draw(mid)
        for o in objs:
            if o["label"] == "solar_panel":
                poly(d, o["points"], C_OK, 1, k)
        for o in bad:
            poly(d, o["points"], C_HS if o["label"] == "hotspot" else C_CK, 3, k)
        xs, ys = [x for o in near for x, _ in o["points"]], [y for o in near for _, y in o["points"]]
        z, kz, (X0, Y0) = zoom(img, (min(xs), min(ys), max(xs), max(ys)), 1.0 if pick else 0.25, H, 330)
        d = ImageDraw.Draw(z)
        for n, o in enumerate(bad, 1):
            q = [(x - X0, y - Y0) for x, y in o["points"]]
            poly(d, q, C_HS if o["label"] == "hotspot" else C_CK, 3, kz)
            cx, cy = kz * min(x for x, _ in q), max(kz * min(y for _, y in q), 30)
            d.rectangle([cx, cy - 26, cx + 22, cy], fill=(255, 255, 255))
            d.text((cx + 5, cy - 26), str(n), font=F(20, True), fill=INK)
        lines = [(f"{n}  {ZH[o['label']]}：{o['reason']}", INK, False) for n, o in enumerate(bad, 1)]
        left = hstack([titled(orig, "原始影像", 17), titled(mid, "系統輸出", 17), titled(z, "放大" + ("（hotspot " + "、".join(map(str, pick)) + "）" if pick else ""), 17)], 10)
        rows.append(titled(vstack([left, textbox(lines, W, 19, 2, 0)], 2), f"{tag} {title}", 22, True))
        md += [f"- {tag} `{key}`：panel {len(objs) - len(bad)} 個；" + "；".join(f"{n} {ZH[o['label']]}「{o['reason']}」" for n, o in enumerate(bad, 1)) + "。"]
    lg = legend([(C_HS, "系統輸出：hotspot", False), (C_CK, "系統輸出：crack", False), (C_OK, "系統輸出：正常 panel", False)])
    save(vstack(rows + [lg], 22), "fig10_test_output.png")
    write_md(10, md)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", nargs="*", type=int, default=[3, 4, 5, 6, 7, 8, 9, 10])        # 7 also writes the figure of the final system's errors (notes: fig11.md)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_figs_cases.json"), encoding="utf-8"))
    if 3 in a.fig:
        fig3()
    if 4 in a.fig:
        fig4()
    if 5 in a.fig:
        fig5(tuple(cfg["fig5"]))
    if 6 in a.fig:
        fig6([tuple(c) for c in cfg["success"]])
    if 7 in a.fig:
        fig7([tuple(c) for c in cfg["attempts"]], [tuple(c) for c in cfg["errors"]])
    if 8 in a.fig:
        fig8(cfg["fig8"]["near"], cfg["fig8"]["far"])
    if 9 in a.fig:
        fig9(cfg["fig9"])
    if 10 in a.fig:
        fig10([(*c[:3], c[3]) for c in cfg["test_output"]])
    parts = [open(os.path.join(CACHE, f"fig{n}.md"), encoding="utf-8").read() for n in (3, 4, 5, 6, 7, 11, 8, 9, 10) if os.path.exists(os.path.join(CACHE, f"fig{n}.md"))]
    head = ["# 報告圖 3–8（與補充圖 9）的資料說明", "",
            "由 `analysis/report_figs.py` 產生（CPU；只讀取既有的快取輸出，未重新訓練任何模型）。重新產生：`python analysis/report_figs.py [--fig 3 4 5 6 7 8 9]`。"
            "案例的選擇寫在 `analysis/report_figs_cases.json`。", "",
            "用詞：panel（solar_panel）、hotspot、crack、群組（G01–G12）、leave-one-group-out cross-validation。", ""]
    open(os.path.join(OUT, "figures.md"), "w", encoding="utf-8").write("\n".join(head) + "\n" + "\n".join(parts))
    print("figures.md written")


if __name__ == "__main__":
    main()
