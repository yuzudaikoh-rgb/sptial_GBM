"""GSE237183 (Greenwald et al.) — spot-level test of the Ivy GAP spatial claim.

Why this dataset: 13 IDH-wt GBM Visium sections, several per patient, each with
thousands of spots. Correlations are computed WITHIN each section, so the
patient confounding that sinks the small ROI cohorts cannot occur; the
per-section estimates are then combined across sections.

Ivy GAP anatomic regions have no direct Visium label, so they are replaced by
molecular proxies measured on the same spots:

  LE / IT  (前沿/浸润)   -> normal-brain programme (neurons, oligodendrocytes, homeostatic MG)
  HBV / MVP (血管)       -> vascular programme (endothelium, pericytes)
  PNZ / PAN (坏死周边)   -> hypoxia programme

Predictions taken from the PPT's Ivy GAP figure:

  P1  C3/S03288 is depleted where the normal-brain programme is high.
  P2  AP-TAM, relative to total TAM, tracks vessels and falls with hypoxia.
  P3  C3, relative to total TAM, tracks hypoxia — i.e. C3 and AP-TAM
      dissociate along the vascular -> perinecrotic axis.

Region labels that DO exist (infiltrating / T1 contrast-enhancing / bulk /
necrotic) are additionally compared within patient.
"""
import glob
import os
import re

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats

plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})

D = "/tmp/claude-0/s/524512346619/scratchpad/geo_data/gse237183"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# sample key -> (patient, region label)
SAMPLES = {
    "mgh258":    ("MGH258", "未标注"),
    "zh881inf":  ("ZH881", "浸润区"),
    "zh881t1":   ("ZH881", "T1增强区"),
    "zh8811a":   ("ZH881", "瘤体"),
    "zh8811b":   ("ZH881", "瘤体"),
    "zh8812":    ("ZH881", "瘤体"),
    "zh916bulk": ("ZH916", "瘤体"),
    "zh916inf":  ("ZH916", "浸润区"),
    "zh916t1":   ("ZH916", "T1增强区"),
    "zh1007inf": ("ZH1007", "浸润区"),
    "zh1007nec": ("ZH1007", "坏死区"),
    "zh1019inf": ("ZH1019", "浸润区"),
    "zh1019t1":  ("ZH1019", "T1增强区"),
}

SIGS = {
    "C3_S03288": ["S100A8", "S100A9", "VCAN", "FCN1", "AREG", "EREG",
                  "CD44", "CD52", "NCF2", "FGR", "FLNA"],
    "C3_myeloid_core": ["S100A8", "S100A9", "NCF2", "FGR"],
    "TAM_abundance": ["AIF1", "C1QA", "C1QB", "C1QC", "CD14", "CD68", "CSF1R",
                      "TYROBP", "FCER1G", "ITGAM", "MRC1", "CD163", "MSR1", "LYZ", "SPI1"],
    "AP_TAM_MHCII": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1",
                     "HLA-DMA", "CD74", "CIITA"],
    "Hypoxia": ["CA9", "VEGFA", "SLC2A1", "LDHA", "PGK1", "ADM", "NDRG1", "BNIP3",
                "ENO1", "ALDOA", "P4HA1", "HK2"],
    "Vascular": ["PECAM1", "VWF", "CLDN5", "FLT1", "ENG", "ANGPT2", "ESAM", "EGFL7"],
    "NormalBrain": ["SNAP25", "SYT1", "RBFOX3", "MBP", "PLP1", "MOG", "P2RY12",
                    "TMEM119", "CX3CR1", "GJA1"],
}


def read_h5(path):
    with h5py.File(path, "r") as f:
        g = f["matrix"]
        shape = tuple(g["shape"][:])
        M = sparse.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
        names = np.array([x.decode() for x in g["features"]["name"][:]])
    return M.tocsr(), names


def score_sample(path):
    """Returns two score frames.

    z   : genes z-scored WITHIN the section. Use only for within-section
          correlations — section medians are ~0 by construction, so these
          values are NOT comparable between sections.
    abs : mean log1p(CP10K) over the gene set, no centring. Comparable
          between sections, so this is what region comparisons use.
    """
    M, names = read_h5(path)                      # genes x spots
    tot = np.asarray(M.sum(axis=0)).ravel()
    keep = tot >= 500                             # drop very shallow spots
    M, tot = M[:, keep], tot[keep]
    cpm = sparse.csr_matrix(M.multiply(1e4 / tot))   # CP10K
    zo, ao, cov = {}, {}, {}
    for name, genes in SIGS.items():
        rows = [i for i, g in enumerate(names) if g in set(genes)]
        cov[name] = len({names[i] for i in rows})
        sub = np.log1p(np.asarray(cpm[rows].todense()))
        ao[name] = sub.mean(axis=0)
        sd = sub.std(axis=1, keepdims=True)
        sd[sd == 0] = np.nan
        zo[name] = np.nanmean((sub - sub.mean(axis=1, keepdims=True)) / sd, axis=0)
    out = []
    for d in (zo, ao):
        df = pd.DataFrame(d)
        df["C3_rel_TAM"] = df["C3_S03288"] - df["TAM_abundance"]
        df["C3core_rel_TAM"] = df["C3_myeloid_core"] - df["TAM_abundance"]
        df["APTAM_rel_TAM"] = df["AP_TAM_MHCII"] - df["TAM_abundance"]
        out.append(df)
    return out[0], out[1], cov


def fisher_combine(rhos, ns):
    """Random-effects-free combination of within-sample Spearman rho."""
    rhos, ns = np.asarray(rhos, float), np.asarray(ns, float)
    ok = np.isfinite(rhos) & (ns > 3)
    z = np.arctanh(np.clip(rhos[ok], -0.999, 0.999))
    w = ns[ok] - 3
    zbar = (z * w).sum() / w.sum()
    se = 1 / np.sqrt(w.sum())
    p = 2 * stats.norm.sf(abs(zbar / se))
    # also a sign test across sections, which makes no distributional assumption
    pos = int((rhos[ok] > 0).sum())
    p_sign = stats.binomtest(pos, ok.sum(), 0.5).pvalue
    return np.tanh(zbar), p, pos, int(ok.sum()), p_sign


PAIRS = [
    ("C3_S03288", "NormalBrain", "P1  C3 vs 正常脑程序", "负"),
    ("C3_rel_TAM", "NormalBrain", "P1  C3(校TAM) vs 正常脑", "负"),
    ("APTAM_rel_TAM", "Vascular", "P2  AP-TAM(校TAM) vs 血管", "正"),
    ("APTAM_rel_TAM", "Hypoxia", "P2  AP-TAM(校TAM) vs 缺氧", "负"),
    ("C3_rel_TAM", "Hypoxia", "P3  C3(校TAM) vs 缺氧", "正"),
    ("C3core_rel_TAM", "Hypoxia", "P3  C3核心4基因(校TAM) vs 缺氧", "正"),
    ("C3_rel_TAM", "Vascular", "对照  C3(校TAM) vs 血管", "—"),
    ("C3_S03288", "Hypoxia", "对照  C3原始(未校TAM) vs 缺氧", "—"),
    ("TAM_abundance", "Hypoxia", "对照  泛TAM总量 vs 缺氧", "—"),
]


def main():
    per_sample, per_abs, cov0 = {}, {}, None
    for path in sorted(glob.glob(f"{D}/*.h5")):
        key = re.search(r"GSM\d+_([a-z0-9]+)_filtered", os.path.basename(path)).group(1)
        df, dabs, cov = score_sample(path)
        per_sample[key] = df
        per_abs[key] = dabs
        cov0 = cov
        print(f"  {key:<11} {len(df):>5} spots  患者 {SAMPLES[key][0]:<7} {SAMPLES[key][1]}")
    print("\n基因覆盖:", {k: f"{v}/{len(SIGS[k])}" for k, v in cov0.items()})

    print("\n" + "=" * 92)
    print("样本内 Spearman 相关，跨 13 个切片合并（每个切片自成对照，无患者混杂）")
    print("=" * 92)
    rows = []
    for a, b, lab, pred in PAIRS:
        rhos, ns = [], []
        for k, df in per_sample.items():
            r, _ = stats.spearmanr(df[a], df[b])
            rhos.append(r)
            ns.append(len(df))
        rbar, p, pos, tot, psign = fisher_combine(rhos, ns)
        rows.append(dict(对比=lab, 预测方向=pred, 合并rho=rbar,
                         负向切片=f"{tot - pos}/{tot}", 符号检验p=psign,
                         rho范围=f"{min(rhos):+.2f}~{max(rhos):+.2f}"))
    res = pd.DataFrame(rows)
    print(res.to_string(index=False, float_format=lambda v: f"{v:9.3f}"))
    res.to_csv(f"{OUT}/gse237183_within_section_correlations.tsv", sep="\t", index=False)

    # ---- region comparison, within patient -------------------------------
    print("\n" + "=" * 92)
    print("患者内区域比较（每张切片 spot 中位数；用跨切片可比的 log-CP10K 标度，非 z 分）")
    print("=" * 92)
    med = []
    for k, df in per_abs.items():
        pt, reg = SAMPLES[k]
        m = df.median(numeric_only=True).to_dict()
        m.update(sample=k, patient=pt, region=reg, n_spots=len(df))
        med.append(m)
    med = pd.DataFrame(med)
    show = ["C3_S03288", "C3_rel_TAM", "AP_TAM_MHCII", "APTAM_rel_TAM",
            "TAM_abundance", "Hypoxia", "Vascular", "NormalBrain"]
    print(med.set_index(["patient", "region", "sample"])[show]
          .sort_index().to_string(float_format=lambda v: f"{v:7.2f}"))
    med.to_csv(f"{OUT}/gse237183_section_medians.tsv", sep="\t", index=False)

    print("\n患者内 T1增强区 − 浸润区（ZH881 / ZH916 / ZH1019）:")
    for m in show:
        ds = []
        for pt in ["ZH881", "ZH916", "ZH1019"]:
            s = med[med.patient == pt]
            t1 = s[s.region == "T1增强区"][m]
            inf = s[s.region == "浸润区"][m]
            if len(t1) and len(inf):
                ds.append(f"{pt} {t1.mean() - inf.mean():+.2f}")
        print(f"  {m:<16} " + "  ".join(ds))
    print("\n患者内 坏死区 − 浸润区（ZH1007）:")
    s = med[med.patient == "ZH1007"]
    for m in show:
        d = s[s.region == "坏死区"][m].mean() - s[s.region == "浸润区"][m].mean()
        print(f"  {m:<16} {d:+.2f}")

    make_figure(per_sample, res, med)
    return per_sample, res, med


def make_figure(per_sample, res, med):
    fig = plt.figure(figsize=(15.6, 4.7))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 1, 1, 1.05], wspace=0.40)

    ax = fig.add_subplot(gs[0])
    r = res.iloc[::-1]
    col = ["#B5473A" if p == "正" else "#4A6FA5" if p == "负" else "#9AA5B1"
           for p in r["预测方向"]]
    y = np.arange(len(r))
    ax.barh(y, r["合并rho"], color=col, height=0.66, lw=0)
    ax.set_yticks(y)
    ax.set_yticklabels(r["对比"], fontsize=7.6)
    ax.axvline(0, color="#333", lw=0.9)
    ax.set_xlabel("跨切片合并 Spearman ρ", fontsize=8.5)
    ax.set_title("Ivy GAP 预测在 spot 级的检验\n红=预测正，蓝=预测负，灰=对照",
                 fontsize=9.5, fontweight="bold")

    for ax, (a, b, ttl, yl) in zip(
            [fig.add_subplot(gs[1]), fig.add_subplot(gs[2])],
            [("Hypoxia", "C3_rel_TAM", "C3（校 TAM） vs 缺氧", "C3（校 TAM）评分"),
             ("Hypoxia", "APTAM_rel_TAM", "AP-TAM（校 TAM） vs 缺氧", "AP-TAM（校 TAM）评分")]):
        d = pd.concat(per_sample.values())
        ax.hexbin(d[a], d[b], gridsize=46, cmap="BuPu", bins="log", mincnt=1, lw=0)
        rr, _ = stats.spearmanr(d[a], d[b])
        ax.set_xlabel("缺氧评分（spot）", fontsize=8.5)
        ax.set_ylabel(yl, fontsize=8.5)
        ax.set_title(f"{ttl}\n全部 spot 汇总 ρ = {rr:+.2f}", fontsize=9.5, fontweight="bold")

    # within-patient region contrast, ZH1007 necrotic vs infiltrating
    ax = fig.add_subplot(gs[3])
    s7 = med[med.patient == "ZH1007"]
    items = [("C3_S03288", "C3 / S03288"), ("AP_TAM_MHCII", "AP-TAM"),
             ("TAM_abundance", "泛 TAM 总量"), ("Hypoxia", "缺氧"),
             ("NormalBrain", "正常脑")]
    d = [s7[s7.region == "坏死区"][m].mean() - s7[s7.region == "浸润区"][m].mean()
         for m, _ in items]
    y = np.arange(len(items))[::-1]
    ax.barh(y, d, color=["#C9821A", "#4A6FA5", "#9AA5B1", "#B5473A", "#3C8D5A"],
            height=0.64, lw=0)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in items], fontsize=8)
    ax.axvline(0, color="#333", lw=0.9)
    ax.set_xlabel("Δ log-CP10K（坏死区 − 浸润区）", fontsize=8.5)
    ax.set_title("同一患者内 ZH1007\n坏死区 vs 浸润区", fontsize=9.5, fontweight="bold")

    for a in fig.axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=8)
    fig.suptitle("GSE237183：13 张 IDH-wt GBM Visium 切片，样本内 spot 级检验",
                 fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.115, right=0.985, top=0.80, bottom=0.145)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/gse237183_visium_axis.{ext}", dpi=300)
    print(f"\nsaved {OUT}/gse237183_visium_axis.png")


if __name__ == "__main__":
    main()
