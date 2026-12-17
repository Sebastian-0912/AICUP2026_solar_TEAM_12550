"""Report figures 1 and 2: the inference pipeline and the training / validation flow, drawn as box-and-arrow diagrams.

Coordinates are in units of 1/16 inch with y growing downwards; `Canvas.check()` reports text that leaves its box,
overlaps other text, or is crossed by an arrow, so the layout can be verified without looking at the picture.

Output: final_report/report/figs/fig1_inference.png, fig2_training.png
Usage (repo root, env AICUP): python analysis/report_diagrams.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "final_report/report/figs")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
INK, MUTED, LAB = "#1f2933", "#52606d", "#334e68"
COL = {"in": "#e8eef7", "pre": "#eef3ea", "det": "#fdf1dc", "out": "#f3e9f7", "cls": "#e3f1f4", "txt": "#fbe9e7", "post": "#eeeeee"}
EDGE = {"in": "#4a6fa5", "pre": "#5b8a4a", "det": "#b7791f", "out": "#7b4fa3", "cls": "#2b7a8c", "txt": "#b3513f", "post": "#616e7c"}
U = 16.0                      # units per inch
TH, LP, PV = 3.2, 2.7, 2.2    # title height, line pitch, vertical padding inside a box
TB, SB, G = 5.0, 2.0, 6.0     # stage title band, stage bottom padding, gap between stages


def bh(n):
    """Height of a box with a title and n text lines."""
    return 2 * PV + TH + n * LP


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / U, h / U), dpi=200)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")
        self.texts, self.rects, self.segs = [], [], []     # (artist, owner rect or None), rects, line segments
        self.y = 1.5

    def fp(self, size, bold=False):
        return FontProperties(fname=FB if bold else FONT, size=size)

    def text(self, x, y, s, size, bold=False, color=INK, ha="center", owner=None, bg=False):
        t = self.ax.text(x, y, s, fontproperties=self.fp(size, bold), color=color, ha=ha, va="center", zorder=5,
                         bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.9) if bg else None)
        self.texts.append((t, owner, s))
        return t

    def stage(self, title, inner):
        """Draw the next stage frame; return the y of the top of its boxes."""
        h = TB + inner + SB
        self.ax.add_patch(FancyBboxPatch((1.5, self.y), self.w - 3, h, boxstyle="round,pad=0,rounding_size=1.6", fc="#f7f8fa", ec="#cbd2d9",
                                         lw=0.9, zorder=0))
        self.text(3.4, self.y + TB / 2 + 0.2, title, 10.5, True, MUTED, "left")
        top = self.y + TB
        self.gap = self.y - G / 2            # centre of the gap above this stage
        self.y += h + G
        return top

    def box(self, x, y, w, h, kind, title, lines=(), dashed=False):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=COL[kind], ec=EDGE[kind], lw=1.3, zorder=2,
                                         linestyle="--" if dashed else "-"))
        r = (x, y, w, h)
        self.rects.append(r)
        y0 = y + (h - TH - LP * len(lines)) / 2
        self.text(x + w / 2, y0 + TH / 2, title, 10.5, True, owner=r)
        for i, s in enumerate(lines):
            self.text(x + w / 2, y0 + TH + LP * (i + 0.5), s, 8.6, owner=r)
        return r

    def path(self, pts, dashed=False):
        """Polyline with an arrow head at the last point."""
        ls = "--" if dashed else "-"
        for a, b in zip(pts[:-2], pts[1:-1]):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], color=MUTED, lw=1.2, ls=ls, zorder=4, solid_capstyle="round")
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=11, lw=1.2, color=MUTED, zorder=4, shrinkA=0,
                                          shrinkB=0, linestyle=ls))
        self.segs += list(zip(pts[:-1], pts[1:]))

    def label(self, x, y, s, ha="left"):
        self.text(x + {"left": 0.9, "right": -0.9, "center": 0}[ha], y, s, 8.2, color=LAB, ha=ha, bg=True)

    def check(self, name):
        self.fig.canvas.draw()
        rd, inv = self.fig.canvas.get_renderer(), self.ax.transData.inverted()
        bb = []
        for t, owner, s in self.texts:
            e = t.get_window_extent(rd)
            (x0, y0), (x1, y1) = inv.transform((e.x0, e.y0)), inv.transform((e.x1, e.y1))
            bb.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), owner, s))
        bad = []
        hit = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
        for i, a in enumerate(bb):
            o = a[4]
            if o and (a[0] < o[0] + 0.8 or a[2] > o[0] + o[2] - 0.8 or a[1] < o[1] + 0.5 or a[3] > o[1] + o[3] - 0.5):
                bad.append(f"text leaves its box: {a[5]} ({a[2] - a[0]:.1f} wide, box {o[2]:.1f})")
            if not o:
                for r in self.rects:
                    if hit(a, (r[0], r[1], r[0] + r[2], r[1] + r[3])):
                        bad.append(f"label over a box: {a[5]}")
            for b in bb[i + 1:]:
                if hit(a, b):
                    bad.append(f"texts overlap: {a[5]} / {b[5]}")
            for p, q in self.segs:
                if hit(a, (min(p[0], q[0]) - 0.3, min(p[1], q[1]) - 0.3, max(p[0], q[0]) + 0.3, max(p[1], q[1]) + 0.3)):
                    bad.append(f"arrow through text: {a[5]}")
        for (p, q) in self.segs:                         # an arrow may touch a box only at its ends
            for r in self.rects:
                s = (min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))
                inner = (r[0] + 0.4, r[1] + 0.4, r[0] + r[2] - 0.4, r[1] + r[3] - 0.4)
                if s[0] <= inner[2] and inner[0] <= s[2] and s[1] <= inner[3] and inner[1] <= s[3]:
                    bad.append(f"arrow through a box: {p} -> {q}")
        print(name, "layout problems:", len(bad))
        for b in sorted(set(bad)):
            print("  ", b)

    def save(self, name):
        self.check(name)
        self.fig.savefig(os.path.join(OUT, name), dpi=200, facecolor="white")
        plt.close(self.fig)


def cx(r): return r[0] + r[2] / 2
def cy(r): return r[1] + r[3] / 2
def bot(r): return r[1] + r[3]


def fig1():
    """Inference: three lanes (EO, shared, IR), five rows, no stage frames, so that the figure takes about half a page."""
    H2, H3, H0, G = bh(2), bh(3), bh(0), 7.0
    EX, MX, IX, EW, MW = 4, 47, 87, 35, 32               # lanes: EO, shared, IR
    c = Canvas(126, 3 + 2 * H2 + 2 * H3 + H0 + 4 * G)
    P, L = c.path, c.label
    y1 = 1.5; y2 = y1 + H2 + G; y3 = y2 + H3 + G; y4 = y3 + H3 + G; y5 = y4 + H2 + G
    g1, g2, g3, g4 = y2 - G / 2, y3 - G / 2, y4 - G / 2, y5 - G / 2

    eo = c.box(EX, y1, EW, H2, "in", "EO 影像", ["可見光，1920×1080，696 張", "有效像素遮罩（灰階值 > 8）"])
    al = c.box(MX, y1, MW, H2, "pre", "EO–IR 對位", ["比對兩個有效像素遮罩，", "求縮放倍率與平移"])
    ir = c.box(IX, y1, EW, H2, "in", "IR 影像", ["熱影像，640×512，696 張", "偽彩色 200 張轉灰階（BT.601）"])
    P([(EX + EW, cy(eo)), (MX, cy(al))]); L((EX + EW + MX) / 2, cy(eo) - 1.7, "遮罩", "center")
    P([(IX, cy(ir)), (MX + MW, cy(al))]); L((IX + MX + MW) / 2, cy(ir) - 1.7, "遮罩", "center")

    loc = ["PRB-FPN 偵測器（官方權重）", "SAM 2.1 + SAM 3 外框修正", "逐張選擇外框、重疊框清理"]
    de = c.box(EX, y2, EW, H3, "det", "EO panel 定位", loc)
    gl = c.box(MX, y2, MW, H3, "post", "EO 反光區域", ["亮度明顯高於", "影像中位數的區域"])
    di = c.box(IX, y2, EW, H3, "det", "IR panel 定位", loc)
    P([(cx(eo), bot(eo)), (cx(de), de[1])]); L(cx(eo), g1 - 0.9, "影像、遮罩", "right")
    P([(cx(eo), g1 + 1.6), (MX + 7, g1 + 1.6), (MX + 7, gl[1])]); L((cx(eo) + MX + 7) / 2 + 3, g1 - 0.9, "EO 影像", "center")
    P([(MX + 22, bot(al)), (MX + 22, gl[1])]); L(MX + 22, g1, "對位參數")
    P([(cx(ir), bot(ir)), (cx(di), di[1])]); L(cx(ir), g1, "灰階影像、遮罩")

    ck = c.box(EX, y3, EW, H3, "cls", "crack 判定", ["ResNet-18 crack 分類器", "多視角一致性（ORB + RANSAC）", "解析度條件（panel 數 ≤ 40）"])
    rf = c.box(MX, y3, MW, H3, "post", "反光規則", ["panel 框投影到 EO 影像，", "框內反光比例 ≥ 20% 者", "改為正常 panel"])
    hs = c.box(IX, y3, EW, H3, "cls", "hotspot 判定", ["ResNet-18、DINOv3、手工特徵模型、", "鄰近 panel 比較網路的分數取平均", "灰階用門檻，偽彩色取前 620 名"])
    P([(cx(de), bot(de)), (cx(ck), ck[1])]); L(cx(de), g2, "外框、EO panel 裁切")
    P([(cx(gl), bot(gl)), (cx(rf), rf[1])]); L(cx(gl), g2, "反光區域、對位參數")
    P([(cx(di), bot(di)), (cx(hs), hs[1])]); L(cx(di), g2, "外框、IR panel 裁切")
    P([(IX, cy(hs)), (MX + MW, cy(rf))]); L((IX + MX + MW) / 2, cy(hs) - 1.7, "判定", "center")

    qw = c.box(EX, y4, EW, H2, "txt", "Qwen2.5-0.5B-Instruct", ["官方微調權重，greedy decoding", "輸出對齊到訓練集句子"])
    ru = c.box(IX, y4, EW, H2, "txt", "熱影像量測規則", ["條狀發熱 z ≥ 3：旁路二極體", "否則：隱裂或電性異常"])
    xk, xq = EX + 8, EX + 30
    P([(xk, bot(ck)), (xk, qw[1])]); L(xk, g3 - 0.9, "crack（51 個）")
    P([(MX + 8, bot(rf)), (MX + 8, g3 + 1.6), (xq, g3 + 1.6), (xq, qw[1])]); L(MX + 8, g3 - 0.9, "hotspot（366 個）", "right")
    P([(MX + 24, bot(rf)), (MX + 24, g3 + 1.6), (cx(ru), g3 + 1.6), (cx(ru), ru[1])]); L(MX + 24, g3 - 0.9, "hotspot（673 個）")

    ou = c.box(MX - 8, y5, MW + 16, H0, "in", "提交檔：外框、類別、根因文字")
    P([(cx(qw), bot(qw)), (cx(qw), cy(ou)), (ou[0], cy(ou))]); L(cx(qw), g4 - 0.4, "外框、類別、文字")
    P([(cx(ru), bot(ru)), (cx(ru), cy(ou)), (ou[0] + ou[2], cy(ou))]); L(cx(ru), g4 - 0.4, "外框、類別、文字", "right")
    c.save("fig1_inference.png")


def fig2():
    """Training and validation: five rows, no stage frames."""
    H1, H2, G = bh(1), bh(2), 6.5
    grid = 3.6 + H2 + 2.5 + H2 + 2
    c = Canvas(120, 3 + 3 * H1 + grid + H2 + 4 * G)
    P, L = c.path, c.label
    AX, AW, BX, BW = 4, 73, 82, 34                        # IR lane (two columns), EO lane
    y1 = 1.5; y2 = y1 + H1 + G; y3 = y2 + H1 + G; y4 = y3 + grid + G; y5 = y4 + H2 + G
    g1, g2, g3, g4 = y2 - G / 2, y3 - G / 2, y4 - G / 2, y5 - G / 2

    d = c.box(AX, y1, 112, H1, "in", "主辦單位提供的訓練資料（標註未修改）", ["EO、IR 影像各 1,046 張；多邊形外框、類別、根因文字；12 個群組（G01–G12）"])
    ci = c.box(AX, y2, AW, H1, "pre", "IR panel 裁切（96×96）", ["26,698 個（hotspot 444 個）；另計算同張影像其他 panel 的中位數裁切"])
    ce = c.box(BX, y2, BW, H1, "pre", "EO panel 裁切（160×160）", ["29,905 個（crack 352 個）"])
    P([(cx(ci), bot(d)), (cx(ci), ci[1])]); L(cx(ci), g1, "IR 影像、標註外框")
    P([(cx(ce), bot(d)), (cx(ce), ce[1])]); L(cx(ce), g1, "EO 影像、標註外框", "right")

    c.ax.add_patch(FancyBboxPatch((AX, y3), AW, grid, boxstyle="round,pad=0,rounding_size=1.1", fc="white", ec=EDGE["cls"], lw=1.1, ls="--", zorder=1))
    c.text(AX + AW / 2, y3 + 1.9, "四個 hotspot 模型", 9.4, True, EDGE["cls"])
    w = (AW - 3 * 2.5) / 2
    x1, x2, r1, r2 = AX + 2.5, AX + 5 + w, y3 + 3.6, y3 + 3.6 + H2 + 2.5
    c.box(x1, r1, w, H2, "cls", "ResNet-18 hotspot 分類器", ["ImageNet 權重，全部微調", "亮度與尺寸擴增；3 個 random seed"])
    c.box(x2, r1, w, H2, "cls", "DINOv3 + linear classifier", ["DINOv3 權重凍結", "只訓練 linear classifier"])
    c.box(x1, r2, w, H2, "cls", "手工特徵模型", ["5 個量測值", "logistic regression"])
    c.box(x2, r2, w, H2, "cls", "鄰近 panel 比較網路", ["ImageNet 權重，全部微調", "5 個輸入通道；3 個 random seed"])
    mc = c.box(BX, y3, BW, grid, "cls", "crack 模型", ["ResNet-18 crack 分類器", "（ImageNet 權重，全部微調；", "尺寸、陰影、旋轉擴增）", "", "DINOv3 + linear classifier", "（多視角一致性使用）"])
    fr = (AX, y3, AW, grid)
    P([(cx(ci), bot(ci)), (cx(ci), y3)]); L(cx(ci), g2, "裁切、量測值")
    P([(cx(ce), bot(ce)), (cx(ce), y3)]); L(cx(ce), g2, "裁切", "right")

    cv = c.box(AX, y4, 112, H2, "post", "leave-one-group-out cross-validation（12 次：11 個群組訓練，1 個群組驗證）",
               ["依驗證分數決定門檻與規則：hotspot 門檻（三分數平均 ≥ 0.355 或四分數平均 ≥ 0.268）、", "反光規則、多視角一致性、解析度條件"])
    P([(cx(fr), bot(fr)), (cx(fr), cv[1])]); L(cx(fr), g3, "模型與訓練設定")
    P([(cx(mc), bot(mc)), (cx(mc), cv[1])]); L(cx(mc), g3, "模型與訓練設定", "right")

    fw = c.box(20, y5, 80, H1, "in", "以全部 12 個群組重新訓練（設定不變，取最後一輪的權重）", ["與門檻、規則一起用於推論（圖 1）"])
    P([(cx(cv), bot(cv)), (cx(fw), fw[1])]); L(cx(cv), g4, "門檻與規則")
    c.save("fig2_training.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig1(); fig2()
    print("written", OUT)
