"""GSE254145 per-gene breakdown: which S03288 genes are actually myeloid-restricted?

The 62.9% "TAM expression share" in the PPT was estimated from scRNA-seq, where
neutrophils are largely absent and compartments are inferred. Here the two
compartments were physically segmented on the slide (CD64+ myeloid vs GFAP+
tumour), so each gene's myeloid restriction can be measured directly and
paired within patient+stage.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from gse254145_myeloid_compartment import SIGS, load, parse_meta, OUT

plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})

PANELS = {
    "C3_S03288 (11 基因)": SIGS["C3_S03288"],
    "泛 TAM (15 基因)": SIGS["TAM_abundance"],
    "AP-TAM / MHC-II": SIGS["AP_TAM_MHCII"],
}


def main():
    expr = load()
    meta = parse_meta(expr.columns).set_index("col")
    long = expr.T.join(meta)

    rows = []
    for panel, genes in PANELS.items():
        for g in genes:
            if g not in expr.index:
                rows.append(dict(panel=panel, gene=g, n_pairs=0, delta=np.nan, p=np.nan))
                continue
            sub = long[[g, "patient", "stage", "compartment"]].copy()
            pv = sub.pivot_table(index=["patient", "stage"], columns="compartment",
                                 values=g, aggfunc="first").dropna()
            d = pv["CD64"] - pv["GFAP"]
            p = stats.wilcoxon(pv["CD64"], pv["GFAP"]).pvalue if len(pv) >= 5 else np.nan
            rows.append(dict(panel=panel, gene=g, n_pairs=len(pv), delta=d.mean(),
                             p=p, mean_CD64=pv["CD64"].mean(), mean_GFAP=pv["GFAP"].mean()))
    res = pd.DataFrame(rows)
    # BH within the whole table
    ok = res.p.notna()
    pv_sorted = res.loc[ok, "p"].sort_values()
    m = len(pv_sorted)
    bh = (pv_sorted.values * m / np.arange(1, m + 1))
    bh = np.minimum.accumulate(bh[::-1])[::-1].clip(max=1)
    res.loc[pv_sorted.index, "p_BH"] = bh
    res.to_csv(f"{OUT}/gse254145_per_gene_compartment.tsv", sep="\t", index=False)

    print("CD64+ 髓系区室 vs GFAP+ 肿瘤区室，逐基因配对差值（log2 CPM，n=10 对）")
    print("delta > 0 = 髓系更高\n")
    for panel in PANELS:
        print(f"--- {panel} ---")
        sub = res[res.panel == panel].sort_values("delta", ascending=False)
        for _, r in sub.iterrows():
            if r.n_pairs == 0:
                print(f"  {r.gene:<10}  (panel 中无此基因)")
                continue
            star = "***" if r.p_BH < 0.001 else "**" if r.p_BH < 0.01 else "*" if r.p_BH < 0.05 else "ns"
            print(f"  {r.gene:<10} Δ={r.delta:+6.2f}  p={r.p:.4f}  p_BH={r.p_BH:.4f}  {star}")
        print()

    # ---------------- figure ----------------
    lo = res.delta.min(); hi = res.delta.max()
    pad = 0.12 * (hi - lo)
    xlo, xhi = lo - pad, hi + pad
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.2),
                             gridspec_kw={"width_ratios": [11, 15, 8], "wspace": 0.42})
    for ax, (panel, genes) in zip(axes, PANELS.items()):
        sub = res[res.panel == panel].dropna(subset=["delta"]).sort_values("delta")
        colors = ["#B5473A" if (r.p_BH < 0.05 and r.delta > 0) else
                  "#C9C9C9" if r.p_BH >= 0.05 else "#4A6FA5" for _, r in sub.iterrows()]
        y = np.arange(len(sub))
        ax.barh(y, sub.delta, color=colors, height=0.68, edgecolor="none")
        ax.set_yticks(y)
        ax.set_yticklabels(sub.gene, fontsize=8)
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_title(panel, fontsize=9.5, fontweight="bold", pad=8)
        ax.set_xlabel("Δ log2 CPM (CD64+ 髓系 − GFAP+ 肿瘤)", fontsize=8)
        ax.set_xlim(xlo, xhi)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for yy, (_, r) in zip(y, sub.iterrows()):
            if r.p_BH < 0.05:
                ax.text(r.delta + (0.08 if r.delta > 0 else -0.08), yy, "*",
                        va="center", ha="left" if r.delta > 0 else "right",
                        fontsize=11, color="#333")
    fig.suptitle("GSE254145：按区室分割的 GeoMx WTA — 哪些基因真正限定于髓系？"
                 "（红 = 髓系显著富集，BH<0.05；n=10 配对）",
                 fontsize=10.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/gse254145_per_gene.{ext}", dpi=300)
    print(f"saved {OUT}/gse254145_per_gene.png")
    return res


if __name__ == "__main__":
    main()
