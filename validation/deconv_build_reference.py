"""Step 1 of the deconvolution identifiability pilot: build a labelled reference.

Ten primary IDH-wt GBM scRNA-seq samples (GSE182109, unsorted, so malignant
cells and their real proportions are present). Cells are annotated coarsely by
marker score, then the myeloid compartment is sub-clustered into six states so
that the pilot asks the same question the project asks: can six transcriptionally
similar TAM states be recovered from a bulk mixture?

Sub-clusters found de novo in one dataset are MORE separable than consensus
states defined to be conserved across ten cohorts, so every number this pilot
produces is an optimistic bound on what C1-C6 would achieve.
"""
import glob
import os
import re

import numpy as np
import scanpy as sc
import scipy.io
import scipy.sparse as sp
import pandas as pd

D = "/tmp/claude-0/s/524512346619/scratchpad/geo_data/gse182109"
CACHE = "/tmp/claude-0/s/524512346619/scratchpad/deconv"
os.makedirs(CACHE, exist_ok=True)
MAX_CELLS = 4000          # per sample, to bound memory
sc.settings.verbosity = 1

MARKERS = {
    "Malignant":  ["SOX2", "OLIG1", "OLIG2", "GFAP", "PTPRZ1", "EGFR", "DLL3", "SOX9"],
    "Myeloid":    ["PTPRC", "AIF1", "C1QA", "C1QB", "CSF1R", "TYROBP", "FCER1G", "CD68", "ITGAM"],
    "Tcell":      ["CD3D", "CD3E", "CD2", "IL7R", "CD8A", "TRAC"],
    "Oligo":      ["MBP", "PLP1", "MOG", "MAG", "CNP", "TF"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5", "FLT1", "ESAM"],
    "Pericyte":   ["RGS5", "PDGFRB", "ACTA2", "DCN"],
}


def load_sample(prefix):
    name = re.search(r"GSM\d+_(.+)", prefix).group(1)
    M = scipy.io.mmread(f"{prefix}_matrix.mtx.gz").tocsr()          # genes x cells
    genes = pd.read_csv(f"{prefix}_features.tsv.gz", sep="\t", header=None)
    bc = pd.read_csv(f"{prefix}_barcodes.tsv.gz", sep="\t", header=None)
    sym = (genes[1] if genes.shape[1] > 1 else genes[0]).astype(str).values
    a = sc.AnnData(sp.csr_matrix(M.T.astype(np.float32)),
                   obs=pd.DataFrame(index=[f"{name}_{b}" for b in bc[0].astype(str)]),
                   var=pd.DataFrame(index=sym))
    a.var_names_make_unique()
    a.obs["sample"] = name
    a.obs["patient"] = name.split("-")[0] + "-" + name.split("-")[1]
    sc.pp.filter_cells(a, min_genes=500)
    mito = a.var_names.str.startswith("MT-")
    if mito.sum():
        a.obs["pct_mt"] = np.asarray(a[:, mito].X.sum(1)).ravel() / np.asarray(a.X.sum(1)).ravel() * 100
        a = a[a.obs.pct_mt < 15].copy()
    if a.n_obs > MAX_CELLS:
        np.random.seed(0)
        a = a[np.random.choice(a.n_obs, MAX_CELLS, replace=False)].copy()
    return a


def main():
    out = f"{CACHE}/reference.h5ad"
    if os.path.exists(out):
        print(f"{out} exists; delete it to rebuild")
        return
    prefixes = sorted({p.rsplit("_", 1)[0] for p in glob.glob(f"{D}/*_matrix.mtx.gz")})
    adatas = []
    for p in prefixes:
        a = load_sample(p)
        print(f"  {a.obs['sample'].iloc[0]:<14} {a.n_obs:>5} cells")
        adatas.append(a)
    ad = sc.concat(adatas)
    del adatas
    ad.layers["counts"] = ad.X.copy()
    sc.pp.filter_genes(ad, min_cells=10)
    print(f"\nmerged: {ad.n_obs} cells x {ad.n_vars} genes, "
          f"{ad.obs['patient'].nunique()} patients")

    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    ad.raw = ad
    sc.pp.highly_variable_genes(ad, n_top_genes=2000, batch_key="sample")
    hv = ad[:, ad.var.highly_variable].copy()
    sc.pp.scale(hv, max_value=10)
    sc.tl.pca(hv, n_comps=40, svd_solver="arpack")
    ad.obsm["X_pca"] = hv.obsm["X_pca"]
    del hv
    sc.pp.neighbors(ad, n_neighbors=15, n_pcs=40)
    sc.tl.leiden(ad, resolution=1.0, key_added="leiden", flavor="igraph", n_iterations=2)
    print(f"leiden clusters: {ad.obs.leiden.nunique()}")

    for name, genes in MARKERS.items():
        g = [x for x in genes if x in ad.raw.var_names]
        sc.tl.score_genes(ad, g, score_name=f"sc_{name}", use_raw=True)
    scores = ad.obs[[f"sc_{k}" for k in MARKERS]]
    per_cluster = scores.groupby(ad.obs.leiden, observed=True).mean()
    call = per_cluster.idxmax(axis=1).str.replace("sc_", "", regex=False)
    ad.obs["celltype"] = ad.obs.leiden.map(call).astype(str)
    print("\n每个 leiden 簇的注释:")
    print(per_cluster.round(2).assign(call=call).to_string())
    print("\n细胞类型构成:")
    print(ad.obs.celltype.value_counts().to_string())
    print("\n每例的髓系占比:")
    frac = (ad.obs.groupby("patient", observed=True).celltype
            .apply(lambda s: (s == "Myeloid").mean()).round(3))
    print(frac.to_string())

    del ad.uns["neighbors"], ad.obsp
    ad.write(out)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
