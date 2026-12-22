"""GSE232469 — independent replication of the Ivy GAP spatial conclusion.

This cohort was annotated by pathologists using the Ivy GAP anatomic vocabulary
(Leading Edge, Infiltrating Tumour, Cellular Tumour, CT+Microvascular
Proliferation, Perinecrotic Zone, Pseudo-palisading cells Around Necrosis,
Necrosis), and AOIs were additionally segmented by marker (CD45+ immune,
Ki67+ proliferating, GFAP+ tumour). GeoMx WTA, 14,189 genes.

The three claims from the PPT's Ivy GAP figure, restated as testable predictions:

  H1  C3/S03288 rises along the edge -> vascular/perinecrotic axis,
      and is lowest at the Leading Edge.
  H2  AP-TAM peaks at the vascular front (MVP) and FALLS into necrosis (PAN),
      i.e. it dissociates from C3 in the perinecrotic zone.
  H3  After removing total TAM content, C3_rel_TAM = z(C3) - z(TAM) peaks
      specifically perinecrotically rather than at vessels.

Region counts are small (GBM: MVP n=3, PNZ n=2, PAN n=4, LE n=1), so regions
are collapsed onto the axis and patient is kept as a blocking factor.
Everything is reported with its n; nothing here is well powered on its own.
"""
import gzip
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})

D = "/tmp/claude-0/s/524512346619/scratchpad/geo_data/gse232469"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

SIGS = {
    "C3_S03288": ["S100A8", "S100A9", "VCAN", "FCN1", "AREG", "EREG",
                  "CD44", "CD52", "NCF2", "FGR", "FLNA"],
    "TAM_abundance": ["AIF1", "C1QA", "C1QB", "C1QC", "CD14", "CD68", "CSF1R",
                      "TYROBP", "FCER1G", "ITGAM", "MRC1", "CD163", "MSR1", "LYZ", "SPI1"],
    "AP_TAM_MHCII": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1",
                     "HLA-DMA", "CD74", "CIITA"],
    "Hypoxia": ["CA9", "VEGFA", "SLC2A1", "LDHA", "PGK1", "ADM", "NDRG1", "BNIP3"],
    "Vascular": ["PECAM1", "VWF", "CLDN5", "FLT1", "ENG", "ANGPT2"],
    "Neuron_normalbrain": ["SNAP25", "SYT1", "RBFOX3", "MBP", "PLP1", "P2RY12"],
}

# Ivy GAP label -> position on the edge->vascular->necrosis axis
AXIS = {
    "Tumour Leading Edge": ("LE 前沿", 0),
    "Infiltrating Tumour": ("IT 浸润", 1),
    "Cellular Tumour": ("CT 细胞瘤区", 2),
    "Cellular Tumour + Microvascular Proliferation": ("MVP 微血管增生", 3),
    "Perinecrotic Zone": ("PNZ 坏死周带", 4),
    "Pseudo-palisading cells Around the Necrosis": ("PAN 假栅栏", 5),
    "Necrosis": ("NE 坏死", 6),
}
GROUP = {  # collapsed groups used for the contrasts
    0: "边缘 LE/IT", 1: "边缘 LE/IT", 2: "细胞瘤区 CT",
    3: "血管 MVP", 4: "坏死周边 PNZ/PAN", 5: "坏死周边 PNZ/PAN", 6: "坏死 NE",
}


def load():
    with gzip.open(f"{D}/GSE232469_geo_hts_processed.txt.gz", "rt") as fh:
        cols = fh.readline().rstrip("\n").split("\t")[1:]
        idx, dat = [], []
        for ln in fh:
            p = ln.rstrip("\n").split("\t")
            idx.append(p[0])
            dat.append([float(x) if x else np.nan for x in p[1:1 + len(cols)]])
    expr = pd.DataFrame(dat, index=idx, columns=cols)
    meta = pd.read_csv(f"{D}/aoi_metadata.tsv", sep="\t").set_index("id simple")
    meta = meta.loc[[c for c in expr.columns if c in meta.index]]
    expr = expr[meta.index]
    meta["region"] = [AXIS[v][0] for v in meta["ivygap"]]
    meta["axis"] = [AXIS[v][1] for v in meta["ivygap"]]
    meta["group"] = [GROUP[a] for a in meta["axis"]]
    return expr, meta


def zsig(expr, genes):
    g = [x for x in genes if x in expr.index]
    sub = np.log2(expr.loc[g] + 1)
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
    return z.mean(axis=0), g


def main():
    expr, meta = load()
    print(f"matrix {expr.shape[0]} genes x {expr.shape[1]} AOIs")

    sc = {}
    print("\n--- 基因覆盖 ---")
    for n, genes in SIGS.items():
        s, g = zsig(expr, genes)
        sc[n] = s
        miss = [x for x in genes if x not in expr.index]
        print(f"  {n:<20} {len(g)}/{len(genes)}" + (f"  缺: {miss}" if miss else ""))
    df = meta.join(pd.DataFrame(sc))
    df["C3_rel_TAM"] = df["C3_S03288"] - df["TAM_abundance"]
    df["APTAM_rel_TAM"] = df["AP_TAM_MHCII"] - df["TAM_abundance"]
    df.to_csv(f"{OUT}/gse232469_aoi_scores.tsv", sep="\t")

    gbm = df[df["class"] == "GBM"]
    print(f"\nGBM AOIs: {len(gbm)} / 患者 {sorted(gbm['id sample'].unique())}")
    print(gbm.groupby(["group"]).size().to_string())

    MEASURES = ["C3_S03288", "TAM_abundance", "AP_TAM_MHCII",
                "C3_rel_TAM", "APTAM_rel_TAM", "Hypoxia", "Vascular",
                "Neuron_normalbrain"]

    # ---- H1: monotone trend along the axis (GBM only) --------------------
    print("\n" + "=" * 80)
    print("H1  沿 前沿→血管→坏死 轴的单调趋势（GBM，全部 AOI；患者内中心化后重算）")
    print("=" * 80)
    rows = []
    for m in MEASURES:
        r, p = stats.spearmanr(gbm["axis"], gbm[m])
        cen = gbm.groupby("id sample")[m].transform(lambda v: v - v.mean())
        rc, pc = stats.spearmanr(gbm["axis"], cen)
        rows.append(dict(measure=m, rho_axis=r, p=p, rho_within_patient=rc, p_within=pc))
    h1 = pd.DataFrame(rows)
    print(h1.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    h1.to_csv(f"{OUT}/gse232469_H1_axis_trend.tsv", sep="\t", index=False)

    # ---- group means ------------------------------------------------------
    print("\n" + "=" * 80)
    print("各分区组均值（GBM；括号为 AOI 数）")
    print("=" * 80)
    order = ["边缘 LE/IT", "细胞瘤区 CT", "血管 MVP", "坏死周边 PNZ/PAN", "坏死 NE"]
    tab = gbm.groupby("group")[MEASURES].mean().reindex(order)
    tab.insert(0, "n", gbm.groupby("group").size().reindex(order))
    print(tab.to_string(float_format=lambda v: f"{v:7.2f}"))
    tab.to_csv(f"{OUT}/gse232469_group_means.tsv", sep="\t")

    # ---- H2 / H3: the discriminating contrasts ---------------------------
    print("\n" + "=" * 80)
    print("H2/H3  关键对比：血管 MVP vs 坏死周边 PNZ/PAN（Ivy 预测两者走向相反）")
    print("=" * 80)
    a = gbm[gbm.group == "血管 MVP"]
    b = gbm[gbm.group == "坏死周边 PNZ/PAN"]
    e = gbm[gbm.group == "边缘 LE/IT"]
    rows = []
    for m in MEASURES:
        u = stats.mannwhitneyu(b[m], a[m]) if len(a) and len(b) else None
        ue = stats.mannwhitneyu(gbm[gbm.axis >= 3][m], e[m]) if len(e) else None
        rows.append(dict(measure=m,
                         MVP=a[m].mean(), PNZ_PAN=b[m].mean(),
                         delta_PAN_minus_MVP=b[m].mean() - a[m].mean(),
                         p_MWU=u.pvalue if u else np.nan,
                         edge=e[m].mean(),
                         delta_vascnec_minus_edge=gbm[gbm.axis >= 3][m].mean() - e[m].mean(),
                         p_vs_edge=ue.pvalue if ue else np.nan))
    h2 = pd.DataFrame(rows)
    print(h2.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    h2.to_csv(f"{OUT}/gse232469_H2H3_contrasts.tsv", sep="\t", index=False)
    print(f"\nn: MVP={len(a)}, PNZ/PAN={len(b)}, 边缘={len(e)} —— 功效极低，仅看方向与效应量。")

    # ---- CD45+ immune AOIs only (TAM denominator controlled) -------------
    print("\n" + "=" * 80)
    print("仅 CD45+ 免疫 AOI（髓系为主，分母受控）")
    print("=" * 80)
    im = gbm[gbm["roi type"] == "CD45"]
    print(f"n={len(im)}；分区分布：{im.group.value_counts().to_dict()}")
    for m in ["C3_S03288", "AP_TAM_MHCII", "C3_rel_TAM", "Hypoxia"]:
        r, p = stats.spearmanr(im["axis"], im[m])
        print(f"  {m:<16} vs 轴: rho={r:+.3f} (p={p:.3f})")

    # ---- genotype sanity check -------------------------------------------
    print("\n" + "=" * 80)
    print("附带：IDH-mut 队列里根本没有 MVP / PNZ / PAN / 坏死 AOI")
    print("=" * 80)
    print(df.groupby(["class", "region"]).size().to_string())

    make_figure(gbm, order)
    return df


def make_figure(gbm, order):
    show = [("C3_S03288", "C3 / S03288"), ("AP_TAM_MHCII", "AP-TAM / MHC-II"),
            ("C3_rel_TAM", "C3 − 泛TAM（校 TAM）"), ("Hypoxia", "缺氧")]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.1), sharex=True)
    cols = {"边缘 LE/IT": "#3C8D5A", "细胞瘤区 CT": "#9AA5B1", "血管 MVP": "#B5473A",
            "坏死周边 PNZ/PAN": "#C9821A", "坏死 NE": "#6E4C9A"}
    rng = np.random.default_rng(1)
    for ax, (m, lab) in zip(axes, show):
        for i, grp in enumerate(order):
            v = gbm[gbm.group == grp][m].values
            if not len(v):
                continue
            ax.scatter(rng.normal(i, 0.08, len(v)), v, s=26, color=cols[grp],
                       alpha=0.9, lw=0, zorder=3)
            ax.hlines(v.mean(), i - 0.28, i + 0.28, color=cols[grp], lw=2.4, zorder=4)
        ax.axhline(0, color="#CCC", lw=0.8, zorder=1)
        ax.set_title(lab, fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([o.replace(" ", "\n") for o in order], fontsize=7.5)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("z 评分（AOI 级）", fontsize=9)
    ns = gbm.groupby("group").size().reindex(order).fillna(0).astype(int)
    fig.suptitle("GSE232469：独立队列按 Ivy GAP 分区标注的 GeoMx WTA（3 例 IDH-wt GBM，"
                 f"AOI 数 {', '.join(f'{o.split()[0]}={n}' for o, n in ns.items())}）",
                 fontsize=10.5, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/gse232469_ivygap_axis.{ext}", dpi=300)
    print(f"\nsaved {OUT}/gse232469_ivygap_axis.png")


if __name__ == "__main__":
    main()
