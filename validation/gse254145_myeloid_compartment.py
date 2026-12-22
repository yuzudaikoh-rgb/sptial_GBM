"""GSE254145 — GeoMx DSP WTA on a TMA of patient-matched primary/recurrent GBM,
with CD64+ (myeloid) and GFAP+ (tumour) compartments profiled separately.

Two questions this dataset can answer that bulk ssGSEA cannot:

  Q1 (specificity)  Is the C3/S03288 signature actually myeloid-restricted?
                    CD64+ vs GFAP+ compartment, paired within ROI-pairs.
  Q2 (recurrence)   Does C3 rise at recurrence *inside the myeloid compartment*,
                    where tumour-purity dilution cannot confound it?

Input  : GSE254145_SpatialTranscriptomics_normalized_log2_cpm.xlsx (log2 CPM)
Output : results/gse254145_*.tsv / .png
"""
import os
import re
import sys

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

DATA = "/tmp/claude-0/s/524512346619/scratchpad/geo_data/gse254145/GSE254145_SpatialTranscriptomics_normalized_log2_cpm.xlsx"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

SIGS = {
    "C3_S03288": ["S100A8", "S100A9", "VCAN", "FCN1", "AREG", "EREG",
                  "CD44", "CD52", "NCF2", "FGR", "FLNA"],
    "TAM_abundance": ["AIF1", "C1QA", "C1QB", "C1QC", "CD14", "CD68", "CSF1R",
                      "TYROBP", "FCER1G", "ITGAM", "MRC1", "CD163", "MSR1", "LYZ", "SPI1"],
    "AP_TAM_MHCII": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1",
                     "HLA-DMA", "CD74", "CIITA"],
    "Neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "ELANE", "MPO", "CEACAM8"],
    "Hypoxia": ["CA9", "VEGFA", "SLC2A1", "LDHA", "PGK1", "ADM", "NDRG1", "BNIP3"],
}


def load():
    wb = openpyxl.load_workbook(DATA, read_only=True)
    ws = wb["Sheet1"]
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    cols = [str(c) for c in header[1:]]
    idx, dat = [], []
    for r in rows:
        if r[0] is None:
            continue
        idx.append(str(r[0]).strip())
        dat.append([np.nan if v is None else float(v) for v in r[1:1 + len(cols)]])
    wb.close()
    return pd.DataFrame(dat, index=idx, columns=cols)


def parse_meta(cols):
    """a_38_primary_CD64_long -> patient 38, primary, CD64, long"""
    recs = []
    for c in cols:
        m = re.match(r"^[a-z]+_(\d+)_(primary|recurrent)_(CD64|GFAP)_(long|short)$", c)
        if not m:
            print(f"  ! unparsed column: {c}", file=sys.stderr)
            continue
        recs.append(dict(col=c, patient=m.group(1), stage=m.group(2),
                         compartment=m.group(3), relapse=m.group(4)))
    return pd.DataFrame(recs)


def score(expr, genes):
    """Mean of per-gene z-scores across ROIs (log2 CPM in, z-mean out)."""
    present = [g for g in genes if g in expr.index]
    sub = expr.loc[present]
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
    return z.mean(axis=0), present


def main():
    expr = load()
    meta = parse_meta(expr.columns)
    print(f"matrix: {expr.shape[0]} genes x {expr.shape[1]} ROIs")
    print(f"patients: {sorted(meta.patient.unique(), key=int)}")
    print(meta.groupby(['compartment', 'stage']).size().to_string())

    print("\n--- signature gene coverage ---")
    scores = {}
    for name, genes in SIGS.items():
        s, present = score(expr, genes)
        scores[name] = s
        miss = [g for g in genes if g not in expr.index]
        print(f"  {name:<14} {len(present)}/{len(genes)}" + (f"  missing: {miss}" if miss else ""))

    df = meta.set_index("col").join(pd.DataFrame(scores))
    df.to_csv(f"{OUT}/gse254145_roi_scores.tsv", sep="\t")

    # ---------------- Q1: compartment specificity -------------------------
    print("\n" + "=" * 78)
    print("Q1  Is C3/S03288 myeloid-restricted?  CD64+ vs GFAP+ (paired by patient+stage)")
    print("=" * 78)
    key = ["patient", "stage"]
    wide = df.reset_index().pivot_table(index=key, columns="compartment",
                                        values=list(SIGS), aggfunc="first")
    rows = []
    for sig in SIGS:
        pair = wide[sig].dropna()
        if len(pair) < 3:
            continue
        d = pair["CD64"] - pair["GFAP"]
        w = stats.wilcoxon(pair["CD64"], pair["GFAP"])
        t = stats.ttest_rel(pair["CD64"], pair["GFAP"])
        rows.append(dict(signature=sig, n_pairs=len(pair),
                         mean_CD64=pair["CD64"].mean(), mean_GFAP=pair["GFAP"].mean(),
                         delta=d.mean(), wilcoxon_p=w.pvalue, ttest_p=t.pvalue))
    q1 = pd.DataFrame(rows)
    print(q1.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
    q1.to_csv(f"{OUT}/gse254145_Q1_compartment.tsv", sep="\t", index=False)

    # ---------------- Q2: recurrence inside the myeloid compartment -------
    print("\n" + "=" * 78)
    print("Q2  Does C3 rise at recurrence INSIDE CD64+ myeloid ROIs? (purity-free)")
    print("=" * 78)
    rows = []
    for comp in ["CD64", "GFAP"]:
        sub = df[df.compartment == comp].reset_index()
        pv = sub.pivot_table(index="patient", columns="stage", values=list(SIGS), aggfunc="first")
        for sig in SIGS:
            pair = pv[sig].dropna()
            if len(pair) < 3:
                rows.append(dict(compartment=comp, signature=sig, n_pairs=len(pair),
                                 delta=np.nan, wilcoxon_p=np.nan, ttest_p=np.nan,
                                 n_up=np.nan))
                continue
            d = pair["recurrent"] - pair["primary"]
            w = stats.wilcoxon(pair["recurrent"], pair["primary"])
            t = stats.ttest_rel(pair["recurrent"], pair["primary"])
            rows.append(dict(compartment=comp, signature=sig, n_pairs=len(pair),
                             delta=d.mean(), wilcoxon_p=w.pvalue, ttest_p=t.pvalue,
                             n_up=int((d > 0).sum())))
    q2 = pd.DataFrame(rows)
    print(q2.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
    q2.to_csv(f"{OUT}/gse254145_Q2_recurrence.tsv", sep="\t", index=False)

    # per-patient deltas for the headline signature
    sub = df[df.compartment == "CD64"].reset_index()
    pv = sub.pivot_table(index="patient", columns="stage", values="C3_S03288", aggfunc="first").dropna()
    print("\nPer-patient C3_S03288 in CD64+ compartment (matched pairs):")
    pv["delta"] = pv["recurrent"] - pv["primary"]
    print(pv.to_string(float_format=lambda v: f"{v:7.3f}"))

    return df, q1, q2


if __name__ == "__main__":
    main()
