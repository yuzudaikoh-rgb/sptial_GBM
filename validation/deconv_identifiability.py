"""Step 2: can a C3-like TAM state be recovered from bulk, and which track is safer?

Leave-one-patient-out. For each held-out donor the reference is rebuilt from
the other nine, pseudo-bulk with known composition is simulated from the
held-out donor alone, and three competing exposures are scored against the
ground truth:

  deconv C3/TAM   the deconvolved share of the C3-like state among TAM
  11-gene score   the mean log-CPM of the eleven S03288 genes
  11-gene rel-TAM the same score minus a pan-TAM score, the adjustment used
                  in the Visium analysis

Then the confound that the reference cannot see: perinecrotic malignant cells
expressing S100A8, S100A9, CD44, VCAN, AREG and EREG. The injection is applied
to the mixtures only, never to the reference, on a scale where 1.0 means a
malignant cell expresses these genes as strongly as a C3 cell does.
"""
import os
import re
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.optimize import nnls
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")
CACHE = "/tmp/claude-0/s/524512346619/scratchpad/deconv"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

S03288 = ["S100A8", "S100A9", "VCAN", "FCN1", "AREG", "EREG",
          "CD44", "CD52", "NCF2", "FGR", "FLNA"]
PAN_TAM = ["AIF1", "C1QA", "C1QB", "C1QC", "CD14", "CD68", "CSF1R", "TYROBP",
           "FCER1G", "ITGAM", "MRC1", "CD163", "MSR1", "LYZ", "SPI1"]
INJECT = ["S100A8", "S100A9", "CD44", "VCAN", "AREG", "EREG"]
N_MIX, N_CELLS = 120, 2000
IS_STATE = lambda c: bool(re.fullmatch(r"M\d+", c))


def myeloid_states(ad, k=6):
    my = ad[ad.obs.celltype == "Myeloid"].copy()
    sc.pp.highly_variable_genes(my, n_top_genes=1500, batch_key="sample")
    hv = my[:, my.var.highly_variable].copy()
    sc.pp.scale(hv, max_value=10)
    sc.tl.pca(hv, n_comps=30, svd_solver="arpack")
    my.obsm["X_pca"] = hv.obsm["X_pca"]
    sc.pp.neighbors(my, n_neighbors=15, n_pcs=30)
    for res in (0.30, 0.40, 0.50, 0.60, 0.80, 1.0):
        sc.tl.leiden(my, resolution=res, key_added="m", flavor="igraph", n_iterations=2)
        if my.obs.m.nunique() >= k:
            break
    my = my[my.obs.m.isin(my.obs.m.value_counts().index[:k])].copy()
    my.obs["state"] = "M" + (my.obs.m.cat.codes.astype(int) + 1).astype(str)
    sc.tl.score_genes(my, [g for g in S03288 if g in my.raw.var_names],
                      score_name="s", use_raw=True)
    prof = my.obs.groupby("state", observed=True).s.mean().sort_values()
    print(f"\n髓系亚聚类 (resolution={res}):")
    print(my.obs.state.value_counts().sort_index().to_string())
    print(f"\n各状态 S03288 评分（最高者定为 C3 样状态 = {prof.index[-1]}）:")
    print(prof.round(3).to_string())
    return my, prof.index[-1]


def build_signature(counts, labels, var_names, n_per=120, min_cpm=5):
    P, L = {}, {}
    for lab in sorted(set(labels)):
        m = counts[np.asarray(labels) == lab]
        tot = np.asarray(m.sum(1)).ravel()
        L[lab] = tot.mean()
        P[lab] = np.asarray(m.sum(0)).ravel() / tot.sum() * 1e6
    P = pd.DataFrame(P, index=var_names)
    sel = set()
    for c in P.columns:
        score = (P[c] + 1) / (P.drop(columns=c).max(axis=1) + 1)
        sel |= set(score[P[c] >= min_cpm].sort_values(ascending=False).index[:n_per])
    return P.loc[sorted(sel)], pd.Series(L), P


def deconvolve(S, L, b):
    w, _ = nnls(S.values, b)
    if w.sum() == 0:
        return pd.Series(np.nan, index=S.columns)
    f = (w / w.sum()) / L[S.columns].values
    return pd.Series(f / f.sum(), index=S.columns)


def main():
    ad = sc.read_h5ad(f"{CACHE}/reference.h5ad")
    my, C3 = myeloid_states(ad, k=6)
    ad.obs["comp"] = ad.obs.celltype.astype(str)
    ad.obs.loc[my.obs_names, "comp"] = my.obs.state.values
    ad = ad[ad.obs.comp != "Myeloid"].copy()
    states = sorted((c for c in ad.obs.comp.unique() if IS_STATE(c)), key=lambda c: int(c[1:]))
    counts = ad.layers["counts"].tocsr()
    vn = ad.var_names
    idx = {g: vn.get_loc(g) for g in set(S03288 + PAN_TAM + INJECT) if g in vn}

    tab = pd.crosstab(ad.obs.patient, ad.obs.comp)
    hosts = tab.index[(tab[states].sum(axis=1) >= 250) &
                      ((tab[states] >= 8).sum(axis=1) >= 4)].tolist()
    print("\n每例患者的髓系状态分布:")
    print(tab[states].to_string())
    print(f"\n反卷积成分: {sorted(ad.obs.comp.unique())}")
    print(f"可作留出宿主的患者（髓系 >=300 且 >=5 个状态各 >=10 细胞）: {hosts}")

    # identifiability of the signature matrix, on the full cohort
    S_all, _, P_all = build_signature(counts, ad.obs.comp.values, vn)
    NAMERS = ["S100A8", "S100A9", "VCAN", "FCN1", "CD14", "FCGR3A", "CD163", "MRC1",
              "P2RY12", "TMEM119", "CX3CR1", "HLA-DRA", "MKI67", "SPP1", "APOE", "FCGR1A"]
    print("\n各髓系状态的标志基因表达（CPM），用于确认 M 编号对应什么细胞:")
    print(P_all.loc[[g for g in NAMERS if g in P_all.index], states]
          .round(0).astype(int).to_string())
    cc = np.log1p(S_all[states]).corr()
    off = cc.values[np.triu_indices(len(states), 1)]
    print("\n" + "=" * 80)
    print("Q1  六个髓系状态参考谱两两相关（估计器无关，可识别性的上限）")
    print("=" * 80)
    print(cc.round(3).to_string())
    print(f"\n  状态间相关 中位 {np.median(off):.3f}  区间 {off.min():.3f}~{off.max():.3f}")
    print(f"  髓系六状态子矩阵条件数 {np.linalg.cond(S_all[states].values):.1f}"
          f"（全部成分 {np.linalg.cond(S_all.values):.1f}）")
    hit = [g for g in INJECT if g in S_all.index]
    print(f"\n  注入基因进入标记集的: {hit or '无'}"
          + (f"  -> 其中标记 {C3} 的: "
             f"{[g for g in hit if S_all.loc[g].idxmax() == C3]}" if hit else ""))

    # ---- leave one patient out ------------------------------------------
    rec = []
    for host in hosts:
        rng = np.random.default_rng(abs(hash(host)) % 2**32)
        ref = ~ad.obs.patient.eq(host).values
        S, L, _ = build_signature(counts[ref], ad.obs.comp[ref].values, vn)
        mk = np.array([vn.get_loc(g) for g in S.index])
        c3c = counts[np.where((ad.obs.comp.values == C3) & ~ref)[0]]
        lvl = {g: (c3c[:, idx[g]].sum() / max(c3c.shape[0], 1)) for g in INJECT if g in idx}

        tl = ad.obs.comp[~ref].values
        tc = counts[~ref]
        pool = {c: np.where(tl == c)[0] for c in S.columns}
        pool = {c: v for c, v in pool.items() if len(v) > 0}
        others = [c for c in pool if not IS_STATE(c)]
        st = [c for c in pool if IS_STATE(c)]

        mixes = []
        for _ in range(N_MIX):
            fmy = rng.uniform(0.05, 0.40)
            w = dict(zip(st, rng.dirichlet(np.ones(len(st)) * 0.9) * fmy))
            if others:
                w.update(zip(others, rng.dirichlet([6] + [1] * (len(others) - 1)) * (1 - fmy)))
            rows, lab = [], []
            for c, v in w.items():
                n = int(round(v / sum(w.values()) * N_CELLS))
                if n:
                    rows.append(rng.choice(pool[c], n, replace=True))
                    lab += [c] * n
            rows, lab = np.concatenate(rows), np.array(lab)
            t = {c: float((lab == c).mean()) for c in S.columns}
            t["TAM_total"] = sum(t[c] for c in st)
            t["C3_of_TAM"] = t[C3] / t["TAM_total"] if t["TAM_total"] else np.nan
            mixes.append((np.asarray(tc[rows].sum(0)).ravel().astype(float),
                          int((lab == "Malignant").sum()), t))

        for f in (0.0, 0.1, 0.25, 0.5, 1.0):
            for base, n_mal, t in mixes:
                mix = base.copy()
                for g, v in lvl.items():
                    mix[idx[g]] += f * v * n_mal
                cpm = mix / mix.sum() * 1e6
                e = deconvolve(S, L, cpm[mk])
                tam = e[st].sum()
                z = np.log1p(cpm)
                s11 = float(np.mean([z[idx[g]] for g in S03288 if g in idx]))
                pan = float(np.mean([z[idx[g]] for g in PAN_TAM if g in idx]))
                rec.append(dict(host=host, inject=f,
                                true_C3_of_TAM=t["C3_of_TAM"], true_TAM=t["TAM_total"],
                                deconv_C3_of_TAM=e[C3] / tam if tam else np.nan,
                                deconv_TAM=tam, sig11=s11, sig11_rel=s11 - pan))
    R = pd.DataFrame(rec)
    R.to_csv(f"{OUT}/deconv_lopo_raw.tsv", sep="\t", index=False)

    base = R[R.inject == 0]
    print("\n" + "=" * 80)
    print(f"Q2  留一法回收表现（{len(hosts)} 个留出患者 x {N_MIX} 混合物 = {len(base)}）")
    print("=" * 80)
    rows = []
    for name, col, tgt in [("去卷积 C3/TAM", "deconv_C3_of_TAM", "true_C3_of_TAM"),
                           ("11 基因分数", "sig11", "true_C3_of_TAM"),
                           ("11 基因分数 − 泛TAM", "sig11_rel", "true_C3_of_TAM"),
                           ("去卷积 TAM 总量", "deconv_TAM", "true_TAM"),
                           ("11 基因分数", "sig11", "true_TAM"),
                           ("11 基因分数 − 泛TAM", "sig11_rel", "true_TAM")]:
        ok = np.isfinite(base[col]) & np.isfinite(base[tgt])
        per = base[ok].groupby("host").apply(
            lambda d: pearsonr(d[col], d[tgt])[0] if d[col].std() else np.nan)
        rows.append(dict(指标=name, 对比真值=tgt.replace("true_", ""),
                         Pearson_r=pearsonr(base[col][ok], base[tgt][ok])[0],
                         Spearman=spearmanr(base[col][ok], base[tgt][ok])[0],
                         患者内中位r=float(np.nanmedian(per)),
                         同向患者=f"{int((per > 0).sum())}/{per.notna().sum()}"))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    out.to_csv(f"{OUT}/deconv_recovery.tsv", sep="\t", index=False)

    print("\n" + "=" * 80)
    print("Q3  参考系看不到的缺氧肿瘤表达，对两条轨道的污染（同一批混合物，配对）")
    print("=" * 80)
    print("  注入强度 1.0 = 恶性细胞把这 6 个基因表达到 C3 样状态的每细胞水平")
    print(f"\n{'注入':<7}{'去卷积C3/TAM':>13}{'虚高':>8}{'r':>7}{' |':^3}"
          f"{'11基因':>9}{'虚高':>8}{'r':>7}{' |':^3}{'11基因−泛TAM':>13}{'虚高':>8}{'r':>7}")
    b = {c: base[c].mean() for c in ("deconv_C3_of_TAM", "sig11", "sig11_rel")}
    hyp = []
    for f in (0.0, 0.1, 0.25, 0.5, 1.0):
        d = R[R.inject == f]
        ok = np.isfinite(d.deconv_C3_of_TAM) & np.isfinite(d.true_C3_of_TAM)
        cells, row = [], dict(inject=f)
        for c in ("deconv_C3_of_TAM", "sig11", "sig11_rel"):
            m = d[c].mean()
            r = pearsonr(d[c][ok], d.true_C3_of_TAM[ok])[0]
            cells.append(f"{m:>13.3f}{m/b[c]-1:>+8.0%}{r:>7.3f}" if c == "deconv_C3_of_TAM"
                         else (f"{m:>9.3f}{m/b[c]-1:>+8.0%}{r:>7.3f}" if c == "sig11"
                               else f"{m:>13.3f}{m/b[c]-1:>+8.0%}{r:>7.3f}"))
            row[c], row[c + "_r"] = m, r
        print(f"{f:<7.2f}" + f"{' |':^3}".join(cells))
        hyp.append(row)
    pd.DataFrame(hyp).to_csv(f"{OUT}/deconv_hypoxia_confound.tsv", sep="\t", index=False)
    print(f"\nsaved {OUT}/deconv_recovery.tsv, deconv_hypoxia_confound.tsv, deconv_lopo_raw.tsv")


if __name__ == "__main__":
    main()
