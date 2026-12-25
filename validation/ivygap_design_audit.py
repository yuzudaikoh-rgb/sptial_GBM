"""Ivy GAP design audit: patient x anatomic region, before any expression analysis.

Pulls the Allen Institute's public Ivy GAP sample metadata and answers the one
question that decides whether an anatomic-niche analysis is viable at all:
how many tumours contribute BOTH the perinecrotic and the microvascular
compartment, so that the contrast can be made within patient.

This check exists because GSE232469 looked like a clean replication until the
crosstab showed every perinecrotic ROI came from one patient and every
microvascular ROI from another.

Source: https://glioblastoma.alleninstitute.org/api/v2/gbm/*.csv  (no key needed)
"""
import collections
import csv
import io
import os
import urllib.request

BASE = "https://glioblastoma.alleninstitute.org/api/v2/gbm"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ANAT = "Anatomic Structures RNA Seq"      # pathology-defined, reference histology
CSC = "Cancer Stem Cells RNA Seq"         # regions picked by high/low expression of one gene
REGIONS = ["LE", "IT", "CT", "CTmvp", "CTpan", "CTpnz", "CThbv"]

# members of the C3 / S03288 signature, and the hypoxia axis, that Ivy GAP used
# as *selection* criteria in the Cancer Stem Cells substudy. Samples chosen on
# these genes cannot be used to test a signature containing them.
CIRCULAR = {"CD44", "HIF1A"}


def fetch(name):
    with urllib.request.urlopen(f"{BASE}/{name}.csv", timeout=120) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode("utf-8-sig"))))


def region(acronym):
    return acronym.split("-")[0]


def selector(acronym):
    """The gene a Cancer-Stem-Cells sample was selected on, if any."""
    rest = acronym.split("-", 1)[1] if "-" in acronym else ""
    return {g for g in rest.replace("control-", "").split("-") if g}


def crosstab(rows, regions):
    tab = collections.defaultdict(collections.Counter)
    for x in rows:
        tab[x["tumor_name"]][region(x["structure_acronym"])] += 1
    return tab


def report(tab, regions, title, fh):
    print(f"\n=== {title}: {len(tab)} 例肿瘤 ===", file=fh)
    head = f"{'tumor':<12}" + "".join(f"{g:>7}" for g in regions) + f"{'合计':>7}"
    print(head, file=fh)
    for t in sorted(tab, key=lambda t: -sum(tab[t].values())):
        c = tab[t]
        print(f"{t:<12}" + "".join(f"{c.get(g, 0):>7}" for g in regions)
              + f"{sum(c.values()):>7}", file=fh)
    print(f"{'小计':<10}" + "".join(f"{sum(tab[t].get(g, 0) for t in tab):>7}"
                                    for g in regions), file=fh)


def pairing(tab, fh):
    has = lambda t, g: tab[t].get(g, 0) > 0
    checks = [
        ("有 CTpan（假栅栏坏死周）", lambda t: has(t, "CTpan")),
        ("有 CTmvp（微血管增生）", lambda t: has(t, "CTmvp")),
        ("有 CTpnz（坏死周带）", lambda t: has(t, "CTpnz")),
        ("配对 CTpan + CTmvp", lambda t: has(t, "CTpan") and has(t, "CTmvp")),
        ("配对 CTpan + CT", lambda t: has(t, "CTpan") and has(t, "CT")),
        ("配对 CTpan + LE/IT", lambda t: has(t, "CTpan") and (has(t, "LE") or has(t, "IT"))),
        ("配对 CTpnz + CThbv", lambda t: has(t, "CTpnz") and has(t, "CThbv")),
        ("CTpan+CTmvp+CT 三者齐", lambda t: all(has(t, g) for g in ("CTpan", "CTmvp", "CT"))),
        ("LE/IT/CT/mvp/pan 全有", lambda t: all(has(t, g) for g in
                                                ("LE", "IT", "CT", "CTmvp", "CTpan"))),
    ]
    for label, fn in checks:
        n = sum(fn(t) for t in tab)
        if n:
            print(f"  {label:<26} {n:>3} 例", file=fh)


def main():
    os.makedirs(OUT, exist_ok=True)
    samples, tumors = fetch("rna_seq_samples_details"), fetch("tumor_details")
    td = {x["tumor_name"]: x for x in tumors}

    buf = io.StringIO()
    print(f"Ivy GAP RNA-seq 样本总数 {len(samples)}，肿瘤 "
          f"{len({x['tumor_name'] for x in samples})} 例", file=buf)
    print("子研究构成:", dict(collections.Counter(x["study_name"] for x in samples)), file=buf)

    anat = [x for x in samples if x["study_name"] == ANAT]
    csc = [x for x in samples if x["study_name"] == CSC]
    ta, tc = crosstab(anat, REGIONS), crosstab(csc, REGIONS)

    report(ta, ["LE", "IT", "CT", "CTmvp", "CTpan"],
           "病理分区子研究（reference histology，可用于解剖生态位分析）", buf)
    print("\n患者内配对情况:", file=buf)
    pairing(ta, buf)

    report(tc, ["CT", "CTpnz", "CTpan", "CThbv", "CTmvp"],
           "基因导向子研究 Cancer Stem Cells（按单基因高/低表达挑选）", buf)
    print("\n患者内配对情况:", file=buf)
    pairing(tc, buf)

    bad = [x for x in csc if selector(x["structure_acronym"]) & CIRCULAR]
    print(f"\n循环论证风险：{len(bad)} 个 CSC 样本是按 {sorted(CIRCULAR)} 的表达量挑出来的，"
          f"涉及 {len({x['tumor_name'] for x in bad})} 例肿瘤。", file=buf)
    print("  CD44 是 S03288 的 11 个成员之一；HIF1A 定义缺氧轴本身。这些样本不能用于检验含该基因的签名。",
          file=buf)
    print("  受影响的 structure_acronym:",
          sorted({x["structure_acronym"] for x in bad}), file=buf)

    print("\n=== 病理分区子研究 10 例的临床信息 ===", file=buf)
    print(f"{'tumor':<10}{'手术':<11}{'亚型':<24}{'MGMT':<6}{'EGFRamp':<9}"
          f"{'年龄':<6}{'KPS':<6}{'生存天':<8}配对pan+mvp", file=buf)
    for t in sorted(ta):
        d = td.get(t, {})
        pair = "是" if {"CTpan", "CTmvp"} <= set(ta[t]) else "否"
        print(f"{t:<10}{d.get('surgery',''):<11}{(d.get('molecular_subtype') or 'NA'):<24}"
              f"{d.get('mgmt_methylation',''):<6}{(d.get('egfr_amplification') or 'NA'):<9}"
              f"{(d.get('age_in_years') or 'NA'):<6}{(d.get('initial_kps') or 'NA'):<6}"
              f"{(d.get('survival_days') or 'NA'):<8}{pair}", file=buf)

    rec = [t for t, x in td.items() if x.get("surgery") == "recurrent"]
    print(f"\n全队列复发瘤: {rec}；其中进入病理分区子研究的: "
          f"{[t for t in rec if t in ta] or '无'}", file=buf)
    idh = [k for k in (tumors[0] if tumors else {}) if "idh" in k.lower()]
    print(f"IDH 字段: {idh or '元数据中不存在，无法按 IDH 分层'}", file=buf)

    text = buf.getvalue()
    print(text)
    with open(f"{OUT}/ivygap_design_audit.txt", "w", encoding="utf-8") as f:
        f.write(text)
    with open(f"{OUT}/ivygap_patient_by_region.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["study", "tumor_name", "surgery", "molecular_subtype"] + REGIONS)
        for study, tab in (("anatomic", ta), ("cancer_stem_cells", tc)):
            for t in sorted(tab):
                d = td.get(t, {})
                w.writerow([study, t, d.get("surgery", ""), d.get("molecular_subtype", "")]
                           + [tab[t].get(g, 0) for g in REGIONS])
    print(f"saved {OUT}/ivygap_design_audit.txt")


if __name__ == "__main__":
    main()
