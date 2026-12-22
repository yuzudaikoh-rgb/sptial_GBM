"""GSE174554 — GeoMx DSP on patient-matched primary/recurrent IDH-wt GBM.

Spatial transcriptomics : 1,825-gene panel, 117 ROIs, 10 blocks
Spatial proteomics      : 25 protein targets, ROIs on the same 6 blocks
                          (exactly the three matched primary/recurrent pairs)

NOTE ON ROI MATCHING: the transcriptomic columns are sequential (SF10592D1_1..12)
while the proteomic ROI_IDs are GeoMx labels (005, 006, 002...) and the per-block
ROI counts differ, so the two assays CANNOT be joined ROI-to-ROI. Everything
cross-assay here is therefore done at block level.

Questions:
  Q1  Does C3/S03288 rise at recurrence?  (3 matched pairs, ROI-level + block-level)
  Q2  Is C3 separable from TAM amount across ROIs? (state vs abundance)
  Q3  Protein-level: do myeloid cells lose MHC-II at recurrence?
      HLA-DR normalised to CD68 / CD45, paired across the same 3 patients.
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

D = "/tmp/claude-0/s/524512346619/scratchpad/geo_data/gse174554"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# block -> (patient pair id, stage); from GEO sample characteristics
BLOCK = {
    "SF10592": ("P1", "primary"),   "SF11857": ("P1", "recurrent"),
    "SF11331": ("P2", "primary"),   "SF11720": ("P2", "recurrent"),
    "SF4297":  ("P3", "primary"),   "SF6621":  ("P3", "recurrent"),
    "SF12407": ("P4", "recurrent"), "SF12754": ("P4", "recurrent"),  # both recurrent in GEO
    "SF11082": ("U1", "primary"),   "SF11873": ("U2", "primary"),
}
PAIRS = ["P1", "P2", "P3"]

SIGS = {
    "C3_S03288": ["S100A8", "S100A9", "VCAN", "FCN1", "AREG", "EREG",
                  "CD44", "CD52", "NCF2", "FGR", "FLNA"],
    "C3_myeloid_only": ["S100A8", "S100A9", "NCF2", "FGR"],   # genes that survived GSE254145
    "TAM_abundance": ["AIF1", "C1QA", "C1QB", "C1QC", "CD14", "CD68", "CSF1R",
                      "TYROBP", "FCER1G", "ITGAM", "MRC1", "CD163", "MSR1", "LYZ", "SPI1"],
    "Hypoxia": ["VEGFA", "SLC2A1", "LDHA", "PGK1", "ADM", "NDRG1", "BNIP3", "HIF1A"],
}


def load_rna():
    with gzip.open(f"{D}/GSE174554_Spatial_transcriptomic_matrix.txt.gz", "rt") as fh:
        head = fh.readline().split()
        cols = [c.strip('"') for c in head]
        idx, dat = [], []
        for line in fh:
            parts = line.split()
            idx.append(parts[0].strip('"'))
            dat.append([float(x) for x in parts[1:1 + len(cols)]])
    df = pd.DataFrame(dat, index=idx, columns=cols)
    block = [next(b for b in BLOCK if c.startswith(b)) for c in df.columns]
    meta = pd.DataFrame({"roi": df.columns, "block": block})
    meta["pair"] = [BLOCK[b][0] for b in meta.block]
    meta["stage"] = [BLOCK[b][1] for b in meta.block]
    return df, meta.set_index("roi")


def zscore_sig(expr, genes):
    present = [g for g in genes if g in expr.index]
    sub = np.log2(expr.loc[present] + 1)
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
    return z.mean(axis=0), present


def main():
    expr, meta = load_rna()
    print(f"transcriptomics: {expr.shape[0]} genes x {expr.shape[1]} ROIs, "
          f"{meta.block.nunique()} blocks")
    print(meta.groupby(["stage"]).size().to_string())

    scores = {}
    print("\n--- panel coverage ---")
    for name, genes in SIGS.items():
        s, present = zscore_sig(expr, genes)
        scores[name] = s
        print(f"  {name:<17} {len(present)}/{len(genes)}  使用: {present}")
    df = meta.join(pd.DataFrame(scores))
    df.to_csv(f"{OUT}/gse174554_roi_scores.tsv", sep="\t")

    # ---- Q1 recurrence ---------------------------------------------------
    print("\n" + "=" * 78)
    print("Q1  复发 vs 初发（3 对配对；块内 ROI 先取中位数，再做配对检验）")
    print("=" * 78)
    rows = []
    blockmean = df.groupby(["pair", "stage", "block"])[list(SIGS)].median().reset_index()
    for sig in SIGS:
        pv = blockmean[blockmean.pair.isin(PAIRS)].pivot_table(
            index="pair", columns="stage", values=sig, aggfunc="first").dropna()
        d = pv["recurrent"] - pv["primary"]
        # n=3: exact sign test / paired t only, Wilcoxon has no power at n=3
        t = stats.ttest_rel(pv["recurrent"], pv["primary"])
        rows.append(dict(signature=sig, n_pairs=len(pv), mean_delta=d.mean(),
                         n_up=int((d > 0).sum()), ttest_p=t.pvalue,
                         deltas=", ".join(f"{v:+.2f}" for v in d)))
        # ROI-level Mann-Whitney across all blocks (not paired, for context)
        a = df[df.stage == "recurrent"][sig]
        b = df[df.stage == "primary"][sig]
        rows[-1]["roi_level_MWU_p"] = stats.mannwhitneyu(a, b).pvalue
        rows[-1]["roi_median_delta"] = a.median() - b.median()
    q1 = pd.DataFrame(rows)
    print(q1.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    q1.to_csv(f"{OUT}/gse174554_Q1_recurrence.tsv", sep="\t", index=False)
    print("\n注意：n=3 配对，统计功效极低；ROI 级 MWU 为伪重复，仅作描述。")

    # ---- Q2 state vs amount ---------------------------------------------
    print("\n" + "=" * 78)
    print("Q2  C3 与 TAM 总量在 ROI 层面是否可分离？")
    print("=" * 78)
    for sig in ["C3_S03288", "C3_myeloid_only"]:
        r, p = stats.spearmanr(df[sig], df["TAM_abundance"])
        rh, ph = stats.spearmanr(df[sig], df["Hypoxia"])
        print(f"  {sig:<17} vs TAM_abundance: rho={r:+.3f} (p={p:.2e})   "
              f"vs Hypoxia: rho={rh:+.3f} (p={ph:.2e})")
    r, p = stats.spearmanr(df["C3_S03288"], df["C3_myeloid_only"])
    print(f"  完整 11 基因 vs 仅髓系 4 基因: rho={r:+.3f} (p={p:.2e})")

    # ---- Q3 protein ------------------------------------------------------
    print("\n" + "=" * 78)
    print("Q3  蛋白层面：复发时髓系细胞是否丢失 MHC-II？")
    print("=" * 78)
    prot = pd.read_csv(f"{D}/GSE174554_Spatial_proteomics_matrix.txt.gz", sep="\t")
    prot["block"] = prot["Scan_ID"].str.split().str[0]
    prot = prot[prot.block.isin(BLOCK)]
    prot["pair"] = [BLOCK[b][0] for b in prot.block]
    prot["stage"] = [BLOCK[b][1] for b in prot.block]
    print(f"proteomics: {len(prot)} ROIs over {prot.block.nunique()} blocks "
          f"({sorted(prot.block.unique())})")
    # housekeeping-normalise then build ratios
    hk = prot[["GAPDH", "Histone H3", "S6"]].apply(lambda c: c / c.median())
    prot["_norm"] = hk.mean(axis=1)
    for m in ["HLA-DR", "CD68", "CD45", "CD11c", "CD3", "CD8", "PD-L1", "Ki-67"]:
        prot[f"n_{m}"] = prot[m] / prot["_norm"]
    prot["HLADR_per_CD68"] = prot["n_HLA-DR"] / prot["n_CD68"]
    prot["HLADR_per_CD45"] = prot["n_HLA-DR"] / prot["n_CD45"]
    prot.to_csv(f"{OUT}/gse174554_proteomics_roi.tsv", sep="\t", index=False)

    rows = []
    bm = prot.groupby(["pair", "stage", "block"])[
        ["n_HLA-DR", "n_CD68", "n_CD45", "n_CD11c", "n_CD3", "n_CD8",
         "HLADR_per_CD68", "HLADR_per_CD45"]].median().reset_index()
    for m in ["n_HLA-DR", "n_CD68", "n_CD45", "n_CD11c", "n_CD3", "n_CD8",
              "HLADR_per_CD68", "HLADR_per_CD45"]:
        pv = bm[bm.pair.isin(PAIRS)].pivot_table(index="pair", columns="stage",
                                                 values=m, aggfunc="first").dropna()
        if len(pv) < 3:
            continue
        d = pv["recurrent"] - pv["primary"]
        lf = np.log2(pv["recurrent"] / pv["primary"])
        t = stats.ttest_rel(pv["recurrent"], pv["primary"])
        rows.append(dict(marker=m, n_pairs=len(pv), mean_log2FC=lf.mean(),
                         n_up=int((d > 0).sum()), ttest_p=t.pvalue,
                         log2FCs=", ".join(f"{v:+.2f}" for v in lf)))
    q3 = pd.DataFrame(rows)
    print(q3.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    q3.to_csv(f"{OUT}/gse174554_Q3_protein.tsv", sep="\t", index=False)

    make_figure(df, prot, q1)
    return df, prot


def make_figure(df, prot, q1):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3))
    pal = {"primary": "#4A6FA5", "recurrent": "#B5473A"}

    ax = axes[0]
    order = ["SF10592", "SF11857", "SF11331", "SF11720", "SF4297", "SF6621"]
    data = [df[df.block == b]["C3_S03288"].values for b in order]
    bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#222", lw=1.3))
    for patch, b in zip(bp["boxes"], order):
        patch.set_facecolor(pal[BLOCK[b][1]])
        patch.set_alpha(0.55)
        patch.set_edgecolor(pal[BLOCK[b][1]])
    for i, b in enumerate(order, 1):
        v = df[df.block == b]["C3_S03288"].values
        ax.scatter(np.random.default_rng(0).normal(i, 0.07, len(v)), v, s=9,
                   color=pal[BLOCK[b][1]], zorder=3, alpha=0.85, lw=0)
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels([f"{b}\n{'初发' if BLOCK[b][1]=='primary' else '复发'}"
                        for b in order], fontsize=7.5)
    for x in (2.5, 4.5):
        ax.axvline(x, color="#CCC", lw=0.8, ls="--")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.22 * (hi - lo))
    for i, lab in zip((1.5, 3.5, 5.5), ("配对 1", "配对 2", "配对 3")):
        ax.text(i, hi + 0.06 * (hi - lo), lab, ha="center", va="bottom",
                fontsize=7.5, color="#666")
    ax.set_ylabel("C3 / S03288 评分（ROI 级）", fontsize=9)
    ax.set_title("每对患者内 C3 评分无一致方向", fontsize=9.5, fontweight="bold", pad=10)

    ax = axes[1]
    ax.scatter(df["TAM_abundance"], df["C3_S03288"], s=14,
               c=[pal[s] for s in df.stage], alpha=0.8, lw=0)
    r, p = stats.spearmanr(df["C3_S03288"], df["TAM_abundance"])
    m, b0 = np.polyfit(df["TAM_abundance"], df["C3_S03288"], 1)
    xs = np.linspace(df["TAM_abundance"].min(), df["TAM_abundance"].max(), 10)
    ax.plot(xs, m * xs + b0, color="#444", lw=1.2, ls="--")
    ax.set_xlabel("泛 TAM 丰度评分", fontsize=9)
    ax.set_ylabel("C3 / S03288 评分", fontsize=9)
    ax.set_title(f"C3 与 TAM 总量高度共线\nSpearman ρ = {r:.2f}, p = {p:.1e}",
                 fontsize=9.5, fontweight="bold")
    for lab, c in (("初发 ROI", pal["primary"]), ("复发 ROI", pal["recurrent"])):
        ax.scatter([], [], s=18, color=c, label=lab, lw=0)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    ax = axes[2]
    bm = prot.groupby(["pair", "stage"])["HLADR_per_CD68"].median().reset_index()
    pv = bm[bm.pair.isin(PAIRS)].pivot_table(index="pair", columns="stage",
                                             values="HLADR_per_CD68")
    for pr in pv.index:
        ax.plot([0, 1], [pv.loc[pr, "primary"], pv.loc[pr, "recurrent"]],
                "-o", color="#555", ms=6, lw=1.3)
        ax.annotate(pr, (1.03, pv.loc[pr, "recurrent"]), fontsize=8, va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["初发", "复发"], fontsize=9)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("HLA-DR / CD68 蛋白比值", fontsize=9)
    ax.set_title("每个巨噬细胞的 MHC-II 蛋白量\n（3 对配对，蛋白组）",
                 fontsize=9.5, fontweight="bold")

    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(labelsize=8)
    fig.suptitle("GSE174554：配对初发/复发 IDH-wt GBM 的 GeoMx 空间数据",
                 fontsize=11, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/gse174554_summary.{ext}", dpi=300)
    print(f"\nsaved {OUT}/gse174554_summary.png")


if __name__ == "__main__":
    main()
