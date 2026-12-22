"""Is the CD64+ gate itself biased against C3 cells?

FCGR1A/CD64 is up-regulated as monocytes mature into macrophages, so a CD64+
AOI gate should under-sample a freshly-extravasated classical-monocyte state.
If that is happening, the compartment test in GSE254145 understates S03288's
true myeloid restriction.

Test: across ungated ROIs (GSE174554), regress out total myeloid content and
ask whether C3-high ROIs are CD64-poor for their myeloid content.
A negative correlation means C3-rich myeloid cells are CD64-low.
"""
import gzip
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

from gse254145_myeloid_compartment import SIGS, load, parse_meta, score

RNA174 = ("/tmp/claude-0/s/524512346619/scratchpad/geo_data/gse174554/"
          "GSE174554_Spatial_transcriptomic_matrix.txt.gz")


def load_174554():
    with gzip.open(RNA174, "rt") as fh:
        cols = [c.strip('"') for c in fh.readline().split()]
        idx, dat = [], []
        for ln in fh:
            p = ln.split()
            idx.append(p[0].strip('"'))
            dat.append([float(x) for x in p[1:1 + len(cols)]])
    return pd.DataFrame(dat, index=idx, columns=cols)


def zsig(expr, genes):
    g = [x for x in genes if x in expr.index]
    sub = np.log2(expr.loc[g] + 1)
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
    return z.mean(axis=0)


def main():
    print("=" * 74)
    print("CD64 门控是否系统性漏掉 C3 细胞？")
    print("=" * 74)

    expr = load()
    meta = parse_meta(expr.columns).set_index("col")
    c3, _ = score(expr, SIGS["C3_S03288"])
    tam, _ = score(expr, SIGS["TAM_abundance"])
    d = meta.join(pd.DataFrame({"C3": c3, "TAM": tam})).join(expr.loc[["FCGR1A"]].T)
    for comp in ["CD64", "GFAP"]:
        sub = d[d.compartment == comp]
        r1, p1 = stats.spearmanr(sub.C3, sub.FCGR1A)
        r2, p2 = stats.spearmanr(sub.TAM, sub.FCGR1A)
        print(f"GSE254145 {comp}+ AOI (n={len(sub)}): FCGR1A vs C3 rho={r1:+.3f} "
              f"(p={p1:.3f}) | vs 泛TAM rho={r2:+.3f} (p={p2:.3f})")

    e = load_174554()
    c3 = zsig(e, SIGS["C3_S03288"])
    tam = zsig(e, SIGS["TAM_abundance"])
    f = np.log2(e.loc["FCGR1A"] + 1)
    for lab, x in [("FCGR1A vs C3", stats.spearmanr(c3, f)),
                   ("FCGR1A vs 泛TAM", stats.spearmanr(tam, f)),
                   ("C3 vs (FCGR1A − 泛TAM) 残差", stats.spearmanr(c3, f - tam))]:
        print(f"GSE174554 118 ROI: {lab}: rho={x.statistic:+.3f} (p={x.pvalue:.2e})")
    print("\n残差相关 < 0 ⇒ C3 高的 ROI 其 CD64 相对于髓系总量偏低，"
          "即 C3 细胞确为 CD64-low，CD64 门控会低估 S03288。")


if __name__ == "__main__":
    main()
