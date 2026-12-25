"""Figure and calibration summary for the deconvolution identifiability pilot."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, linregress

plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
R = pd.read_csv(f"{OUT}/deconv_lopo_raw.tsv", sep="\t")
H = pd.read_csv(f"{OUT}/deconv_hypoxia_confound.tsv", sep="\t")
b = R[R.inject == 0].dropna(subset=["true_C3_of_TAM", "deconv_C3_of_TAM"])

print("=== 标定（真值 vs 估计，留出患者合并）===")
for col, lab in [("deconv_C3_of_TAM", "去卷积 C3/TAM"), ("sig11", "11 基因分数")]:
    s = linregress(b.true_C3_of_TAM, b[col])
    print(f"  {lab:<16} 斜率 {s.slope:+.3f}  截距 {s.intercept:+.3f}  r {s.rvalue:+.3f}")
print(f"  真实 C3/TAM 均值 {b.true_C3_of_TAM.mean():.3f}（范围 "
      f"{b.true_C3_of_TAM.min():.3f}–{b.true_C3_of_TAM.max():.3f}）")
print(f"  去卷积估计均值 {b.deconv_C3_of_TAM.mean():.3f}  "
      f"RMSE {np.sqrt(((b.deconv_C3_of_TAM-b.true_C3_of_TAM)**2).mean()):.3f}")

fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))

ax = axes[0]
states = [f"M{i}" for i in range(1, 7)]
C = np.array([[0.0]*6]*6, float)
vals = """1.000 0.904 0.931 0.885 0.774 0.871
0.904 1.000 0.916 0.948 0.844 0.949
0.931 0.916 1.000 0.856 0.748 0.853
0.885 0.948 0.856 1.000 0.810 0.952
0.774 0.844 0.748 0.810 1.000 0.820
0.871 0.949 0.853 0.952 0.820 1.000"""
C = np.array([[float(x) for x in r.split()] for r in vals.strip().split("\n")])
im = ax.imshow(C, cmap="RdPu", vmin=0.7, vmax=1.0)
ax.set_xticks(range(6), states, fontsize=8)
ax.set_yticks(range(6), states, fontsize=8)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{C[i,j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if C[i, j] > 0.92 else "#333")
ax.set_title("六个髓系状态参考谱两两相关\n中位 0.87，最高 0.95（M4–M6）",
             fontsize=9.5, fontweight="bold")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)

ax = axes[1]
for col, lab, c in [("deconv_C3_of_TAM", "去卷积 C3/TAM", "#B5473A"),
                    ("sig11_z", "11 基因分数", "#4A6FA5")]:
    y = b[col] if col in b else (b.sig11 - b.sig11.mean()) / b.sig11.std() * \
        b.deconv_C3_of_TAM.std() + b.deconv_C3_of_TAM.mean()
    r = pearsonr(b.true_C3_of_TAM, b[col] if col in b else b.sig11)[0]
    ax.scatter(b.true_C3_of_TAM, y, s=7, alpha=0.45, lw=0, color=c,
               label=f"{lab}  r = {r:+.2f}")
lim = [0, max(b.true_C3_of_TAM.max(), b.deconv_C3_of_TAM.max()) * 1.05]
ax.plot(lim, lim, ls="--", lw=0.9, color="#555", zorder=0)
ax.set_xlabel("真实 C3 占 TAM 的比例", fontsize=8.5)
ax.set_ylabel("估计值（11 基因分数已线性缩放）", fontsize=8.5)
ax.legend(fontsize=7.5, frameon=False, loc="upper left")
ax.set_title("留一法：两条轨道对真值的回收\n6 例留出患者 × 120 混合物",
             fontsize=9.5, fontweight="bold")

ax = axes[2]
w = 0.36
x = np.arange(len(H))
ax.bar(x - w/2, H.deconv_C3_of_TAM_r, w, color="#B5473A", lw=0, label="去卷积 C3/TAM")
ax.bar(x + w/2, H.sig11_r, w, color="#4A6FA5", lw=0, label="11 基因分数")
ax.set_xticks(x, [f"{v:g}" for v in H.inject], fontsize=8)
ax.set_xlabel("注入强度（恶性细胞表达这 6 个基因，1.0 = C3 水平）", fontsize=8.5)
ax.set_ylabel("与真实 C3/TAM 的相关 r", fontsize=8.5)
ax.axhline(0, color="#333", lw=0.9)
ax.legend(fontsize=7.5, frameon=False)
ax.set_title("参考系看不到的缺氧肿瘤表达\n去卷积不受影响，签名本就接近 0",
             fontsize=9.5, fontweight="bold")

for a in axes:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(labelsize=8)
fig.suptitle("去卷积可识别性预实验（GSE182109，10 例原发 IDH-wt GBM，39,116 细胞）",
             fontsize=11, fontweight="bold")
fig.subplots_adjust(left=0.055, right=0.985, top=0.79, bottom=0.165, wspace=0.33)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/deconv_identifiability.{ext}", dpi=300)
print(f"\nsaved {OUT}/deconv_identifiability.png")
