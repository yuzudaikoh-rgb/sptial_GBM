"""Story-logic flowchart for the IDH-wt GBM TAM project.

Left column: the narrative chain, each step driven by the question it answers.
Right column: the weakest link at each step and the validation it needs.
Coordinates are in millimetres on a 180 x 262 mm canvas (double-column width).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "Noto Sans CJK SC",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

W, H = 180, 262
MM = 1 / 25.4

ROLE = {  # fill, edge, text
    "frame":    ("#2F3E4E", "#2F3E4E", "white"),
    "neutral":  ("#EEF0F2", "#8C96A1", "#1E2731"),
    "discover": ("#E6EEF7", "#4A6FA5", "#14273F"),
    "claim":    ("#F7E7E6", "#B5473A", "#3B1410"),
    "keystone": ("#FFF1D6", "#C9821A", "#3D2700"),
    "mech":     ("#EFE9F5", "#6E4C9A", "#26153D"),
    "space":    ("#E6F2EA", "#3C8D5A", "#11301C"),
}
GAP_EDGE, GAP_TEXT = "#B03A2E", "#5C1A12"

fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x0, x1, yc, h, text, role, fs=7.0, lw=0.9, bold_first=True):
    fill, edge, tc = ROLE[role]
    ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h,
                                boxstyle="round,pad=0,rounding_size=1.6",
                                fc=fill, ec=edge, lw=lw, zorder=2))
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text((x0 + x1) / 2, yc + h / 2 - 2.2, lines[0], ha="center", va="top",
                fontsize=fs + 0.8, fontweight="bold", color=tc, zorder=3)
        ax.text((x0 + x1) / 2, yc - 1.4, "\n".join(lines[1:]), ha="center", va="center",
                fontsize=fs, color=tc, linespacing=1.45, zorder=3)
    else:
        ax.text((x0 + x1) / 2, yc, text, ha="center", va="center", fontsize=fs,
                color=tc, linespacing=1.45, fontweight="bold" if role == "frame" else "normal",
                zorder=3)
    return yc - h / 2, yc + h / 2


def gap(yc, h, text, fs=6.3):
    x0, x1 = 123, 176
    ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                fc="white", ec=GAP_EDGE, lw=0.8, ls=(0, (3, 2)), zorder=2))
    ax.text(x0 + 2.2, yc, text, ha="left", va="center", fontsize=fs, color=GAP_TEXT,
            linespacing=1.4, zorder=3)
    ax.plot([116.8, x0 - 0.4], [yc, yc], color=GAP_EDGE, lw=0.5, ls=":", zorder=1)


def arrow(x0, y0, x1, y1, label=None, lx=None, ly=None, color="#56606B", rad=0.0, ha="left"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.9, color=color, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0, zorder=1))
    if label:
        ax.text(lx if lx is not None else x0 + 1.5, ly if ly is not None else (y0 + y1) / 2,
                label, fontsize=6.2, color=color, ha=ha, va="center", style="italic")


L, R = 16, 116
CX = (L + R) / 2

ax.text(W / 2, H - 6, "IDH-wt GBM 髓系预后轴：故事逻辑与待补证据", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color="#1E2731")
ax.text(CX, H - 13.5, "故事主线（每一步回答一个问题）", ha="center", fontsize=7.6,
        color="#56606B", fontweight="bold")
ax.text(149.5, H - 13.5, "当前最薄弱环节 → 必须补的验证", ha="center", fontsize=7.6,
        color=GAP_EDGE, fontweight="bold")

# ---- nodes -------------------------------------------------------------
yQ = 232
b, t = box(L, R, yQ, 13,
           "核心问题：为什么髓系预后轴随 IDH 基因型改变？\nIDH-wt GBM 里真正决定预后的髓系状态是什么？",
           "frame", fs=7.3, bold_first=False)
qB = b

yP = 212
b, t = box(L, R, yP, 12,
           "前提（阴性结果）\n泛 TAM 总量在 CGGA / GLASS IDH-wt 不预测生存（p = 0.33 / 0.76）",
           "neutral")
arrow(CX, qB, CX, t)
pB = b
gap(yP, 12, "该阴性结果本身也需校正纯度后复现；\nTCGA 中泛 TAM 却显著（p = 0.039），需解释")

yD = 189
b, t = box(L, R, yD, 18,
           "发现：跨 19 队列保守的 TAM 状态\nMetaNeighbor → 6 个保守状态（C1–C4 BMDM，C5–C6 MG）\n"
           "C3 = 唯一由经典单核主导的状态（67.2%）→ 11 基因 S03288，TAM 特异度 62.9%",
           "discover")
arrow(CX, pB, CX, t)
dB = b
gap(yD, 18, "S100A8/9·FCN1·VCAN 是经典中性粒 / MDSC 程序：\n需排除血管内单核与中性粒污染\n"
            "（反卷积参考加入中性粒与 PBMC 单核；与外周\n单核对照打分；“C3”易与补体 C3 混淆，建议改名）")

yC = 160
hC = 21
mid = CX
b1, t1 = box(L, mid - 2, yC, hC,
             "结论一  状态 > 总量\nC3 多因素：TCGA / CGGA 显著\n校 TAM 后：仅 GLASS 显著\n"
             "（HR 1.38, p = 0.023）", "claim", fs=6.7)
b2, t2 = box(mid + 2, R, yC, hC,
             "结论二  预后轴前移\nIDH-mut：AP-TAM 为最强风险\nIDH-wt：AP-TAM 三队列失效\n"
             "（CGGA 交互 p = 3.0×10$^{-4}$）", "claim", fs=6.7)
arrow(CX - 14, dB, (L + mid - 2) / 2, t1)
arrow(CX + 14, dB, (mid + 2 + R) / 2, t2)
gap(yC, hC, "TCGA 校 TAM p = 0.30、CGGA p = 0.064，\n与“校 TAM 后立即显著”表述矛盾；\n"
            "需校正纯度·MGMT·亚型·缺氧·KPS；\n用 BayesPrism C3/TAM 份额替代 ssGSEA 互校；\n"
            "报 ΔC-index 与 FDR 校正；\n交互仅 CGGA 显著 → 需合并 meta 交互检验")

yK = 129
b, t = box(L, R, yK, 23,
           "★ 故事支点：背景饱和（天花板效应）\nIDH-wt 中 BMDM 扩张约 9 倍，非 C3 背景已成熟至 LGG C1b 水平（δ = 0.038）\n"
           "→ AP-TAM 在患者间方差坍缩（η² 41.9% → 14.3%），失去分辨力\n"
           "→ C3 成为唯一可变的“入口轴”（η² 50.1%，4.57 倍尖峰）",
           "keystone", fs=6.8, lw=1.6)
arrow((L + mid - 2) / 2, b1, CX - 10, t)
arrow((mid + 2 + R) / 2, b2, CX + 10, t, label="为什么 AP-TAM 失效？",
      lx=(mid + 2 + R) / 2 + 2, ly=(b2 + t) / 2)
kB, kT = b, t
gap(yK, 23, "目前只是相关性：需功效 / 动态范围模拟\n证明“方差坍缩 → 检验力丧失”；\n"
            "跨基因型 Slingshot 不等于谱系关系：\n改为 IDH-wt 内部轨迹 + scVelo / CellRank，\n"
            "表述降级为“转录连续体”")

yM = 101
b, t = box(L, R, yM, 17,
           "为何有害：C3 是免疫逃逸的入口态\nC3 位于 C1b 上游（Cliff's δ = 0.84）；GO 无 MHC-II 富集\n"
           "MHC-II→CD4 互作缺失，独有 THBS1–CD47 / ADGRE5–CD55 / SELL–PODXL",
           "mech")
arrow(CX, kB, CX, t, label="C3 做了什么？", lx=CX + 1.5)
mB = b
gap(yM, 17, "CellChat 概率 = 0 是表达阈值产物，且与\n“低 MHC-II”循环论证；全部为 in silico：\n"
            "需 mIHC / 空间共定位 + 单核–T 细胞共培养\n（抗 CD47 / THBS1 敲低）功能实验")

yS = 73
b, t = box(L, R, yS, 22,
           "在哪里：血管入口 → 坏死周边滞留（Ivy GAP）\nHBV / MVP 外渗进入 → PNZ / PAN 滞留（校 TAM 后独峰）\n"
           "缺氧 / 酸中毒阻断向 AP-TAM 成熟，高危入口态持续\n"
           "坏死与 MVP 为 GBM 特有 → 解释为何仅 IDH-wt 发生轴转移",
           "space", fs=6.8)
arrow(CX, mB, CX, t, label="发生在哪里？", lx=CX + 1.5)
sB, sT = b, t
gap(yS, 22, "Ivy GAP 仅 10 / 37 例、LCM 无单细胞分辨率、\n全为原发；绝对峰在 HBV、相对峰在 PNZ——\n"
            "需 Xenium / CosMx 区分管腔内 vs 实质髓系；\n“缺氧阻断成熟”需体外缺氧 / 酸性 / 坏死\n"
            "裂解物诱导实验直接验证")

# feedback loop: spatial niche sustains the keystone
ax.add_patch(FancyArrowPatch((L + 0.2, yS + 4), (L + 0.2, yK - 4), arrowstyle="-|>",
                             mutation_scale=7, lw=1.0, color=ROLE["keystone"][1],
                             connectionstyle="arc3,rad=-0.22", ls=(0, (4, 2)), zorder=1))
ax.text(1.2, (yS + yK) / 2 + 1, "持续招募\n+ 成熟阻断\n= 闭环", fontsize=5.8,
        color=ROLE["keystone"][1], ha="left", va="center", linespacing=1.3)

yB = 47
b, t = box(L, R, yB, 15,
           "边界：C3 是初发基线标志物\n复发期无单向升高（119 对，p = 0.73）\n56.5% 变化由肿瘤纯度下降与 OLIG / TAM 重塑解释",
           "neutral")
arrow(CX, sB, CX, t, label="复发期还能用吗？", lx=CX + 1.5)
bB = b
gap(yB, 15, "纯度能解释复发期变化，也可能解释初发打分；\n建议反向利用：初发 C3 是否预测\n"
            "复发时间 / 复发模式 / MES 转化")

yT = 24
b, t = box(L, R, yT, 13,
           "转化：术前 MRI 无创预测 C3\nROI 聚焦 T1CE 增强环 + 坏死周边 3–5 mm 环带，而非 FLAIR 外缘",
           "frame", fs=6.9)
arrow(CX, bB, CX, t, label="如何无创检测？", lx=CX + 1.5)
gap(yT, 13, "目前仍为假设：可先用 TCGA-GBM / TCIA\n影像 + VASARI 特征做影像–基因关联")

# ---- legend ------------------------------------------------------------
items = [("discover", "发现"), ("claim", "预后结论"), ("keystone", "机制支点"),
         ("mech", "作用机制"), ("space", "空间定位"), ("neutral", "前提 / 边界")]
x = 10
for role, lab in items:
    fill, edge, _ = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, 7.2), 4.2, 3.2, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=fill, ec=edge, lw=0.8))
    ax.text(x + 5.4, 8.8, lab, fontsize=6.2, va="center", color="#1E2731")
    x += 18.5
ax.add_patch(FancyBboxPatch((x + 2, 7.2), 4.2, 3.2, boxstyle="round,pad=0,rounding_size=0.6",
                            fc="white", ec=GAP_EDGE, lw=0.8, ls=(0, (3, 2))))
ax.text(x + 7.4, 8.8, "待补验证", fontsize=6.2, va="center", color=GAP_TEXT)

out = "/home/user/sptial_GBM/story_logic/GBM_TAM_story_flowchart"
fig.savefig(out + ".pdf")
fig.savefig(out + ".svg")
fig.savefig(out + ".png", dpi=300)
print("saved", out)
