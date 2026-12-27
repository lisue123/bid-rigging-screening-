# -*- coding: utf-8 -*-
"""论文图件生成: 三张实验图 (300 dpi PNG + SVG)
  图A 主结果对比条形图 (AUC + AP 双面板)
  图B 联邦分片数量-性能曲线
  图C 多轮 FedAvg 收敛曲线
数据来源: p2_baseline_results.json / p3_results.json (固定v0口径) / p4_federated_results.json
用法: python make_figures.py <预实验目录> <输出目录>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "sans-serif"],
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_STRUCT = "#4477AA"   # 蓝
C_SEM = "#EE7733"      # 橙
C_COMB = "#117733"     # 绿
C_FED = "#CC6677"      # 红
GRAY = "#BBBBBB"


def fig_a(base, out):
    p2 = json.loads((base / "P2/results/p2_baseline_results.json").read_text(encoding="utf-8"))
    p3 = json.loads((base / "P3/results/p3_results.json").read_text(encoding="utf-8"))
    p6 = json.loads((base / "P3/results/p6_primary_pk.json").read_text(encoding="utf-8"))
    p6r = json.loads((base / "P3/results/p6_revision_results.json").read_text(encoding="utf-8"))
    p7 = json.loads((base / "P3/results/p7_gnn_baseline.json").read_text(encoding="utf-8"))
    sb = p2["setting_B_generalization"]
    sup = p3["p3_supervised"]
    items = [
        ("Structure\nonly", sb["gbdt_struct_only"]["auc_mean"], float(sb["gbdt_struct_only"]["ap"].split("±")[0]), C_STRUCT),
        ("TF-IDF only\n(tender-side)", sb["lr_tfidf_only"]["auc_mean"], float(sb["lr_tfidf_only"]["ap"].split("±")[0]), C_SEM),
        ("Struct + graph\n(GBT) primary", p6["auc"], p6["ap"], C_COMB),
        ("Struct + graph\n+ TF-IDF", float(sup["struct_graph_tfidf"]["auc"].split("±")[0]),
         float(sup["struct_graph_tfidf"]["ap"].split("±")[0]), C_FED),
        ("Struct + category\n(LR fusion)", sb["lr"]["auc_mean"], float(sb["lr"]["ap"].split("±")[0]), C_COMB),
        ("GCN\n(end-to-end)", p7["auc_mean"], p7["ap_mean"], C_SEM),
    ]
    labels = [x[0] for x in items]
    aucs = [x[1] for x in items]
    aps = [x[2] for x in items]
    colors = [x[3] for x in items]

    loco = p6r["E1_leave_one_cluster_out"]
    loco_items = [
        ("Full model", p6["ap"], C_COMB),
        ("LOCO\nCARIBEAN", loco["CARIBEAN"]["ap_full"], "#CC3311"),
        ("LOCO\nFLEX PHARMA", loco["FLEX PHARMA"]["ap_full"], C_STRUCT),
        ("LOCO\nHOSPIFARMA", loco["HOSPIFARMA"]["ap_full"], C_STRUCT),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.0))
    for ax, vals, title, lo, hi in (
        (axes[0], aucs, "(a) ROC-AUC", min(aucs) - 0.03, 1.005),
        (axes[1], aps, "(b) PR-AUC (AP)", 0.6, 1.0),
        (axes[2], [x[1] for x in loco_items], "(c) AP under leave-one-cluster-out", 0.0, 1.0),
    ):
        labs = [x[0] for x in loco_items] if ax is axes[2] else labels
        cols = [x[2] for x in loco_items] if ax is axes[2] else colors
        bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62)
        ax.set_ylim(lo, hi)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, fontsize=8, rotation=0 if ax is axes[2] else 20, ha="center" if ax is axes[2] else "right")
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (hi - lo) * 0.015, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_main_results.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_b(base, out):
    p4 = json.loads((base / "P4/results/p4_federated_results.json").read_text(encoding="utf-8"))
    A = p4["A_shard_count"]
    ks = [2, 5, 9, 20, 50, 100]
    aucs = [A[f"random_K{k}"]["auc"] for k in ks]
    aps = [A[f"random_K{k}"]["ap"] for k in ks]
    cen_auc = p4["centralized"]["auc"]
    cen_ap = p4["centralized"]["ap"]
    bb = A["bybuyer_K9"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, vals, ref, reflabel, title in (
        (axes[0], aucs, cen_auc, "Centralized AUC", "(a) AUC vs number of shards K"),
        (axes[1], aps, cen_ap, "Centralized AP", "(b) AP vs number of shards K"),
    ):
        ax.plot(ks, vals, "o-", color=C_FED, label="Random IID shards (one-shot local-fit average)")
        ax.scatter([9], [bb["auc"] if title.startswith("(a)") else bb["ap"]],
                   marker="s", s=70, color=C_COMB, zorder=5, label="By-buyer shards K=9 (non-IID)")
        ax.axhline(ref, ls="--", color=GRAY, label=f"{reflabel} = {ref:.4f}")
        ax.set_xscale("log")
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Number of shards K")
        ax.set_ylim(min(min(vals), ref) - 0.004, max(max(vals), ref) + 0.004)
        ax.set_title(title, fontsize=12)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_federated_shards.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_c(base, out):
    p4 = json.loads((base / "P4/results/p4_federated_results.json").read_text(encoding="utf-8"))
    C = p4["C_multiround"]
    ts = [1, 5, 20, 50]
    aucs_e1 = [C[f"T{t}_E1"]["auc"] for t in ts]
    aucs_e5 = [C[f"T{t}_E5"]["auc"] for t in ts]
    aps_e1 = [C[f"T{t}_E1"]["ap"] for t in ts]
    aps_e5 = [C[f"T{t}_E5"]["ap"] for t in ts]
    cen_auc = p4["centralized"]["auc"]
    cen_ap = p4["centralized"]["ap"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    auc_lo = min(min(aucs_e1), min(aucs_e5), cen_auc) - 0.003
    auc_hi = max(max(aucs_e1), max(aucs_e5), cen_auc) + 0.002
    ap_lo = min(min(aps_e1), min(aps_e5), cen_ap) - 0.01
    ap_hi = max(max(aps_e1), max(aps_e5), cen_ap) + 0.01
    for ax, v1, v5, ref, rl, title, ylim in (
        (axes[0], aucs_e1, aucs_e5, cen_auc, "Centralized", "(a) AUC vs communication rounds T", (auc_lo, auc_hi)),
        (axes[1], aps_e1, aps_e5, cen_ap, "Centralized", "(b) AP vs communication rounds T", (ap_lo, ap_hi)),
    ):
        ax.plot(ts, v1, "o-", color=C_FED, label="Local epochs E=1")
        ax.plot(ts, v5, "s--", color=C_SEM, label="Local epochs E=5")
        ax.axhline(ref, ls="--", color=GRAY, label=f"{rl} = {ref:.4f}")
        ax.set_xticks(ts)
        ax.set_xlabel("Communication rounds T")
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=12)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_federated_convergence.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\豆包工作\电子招投标\预实验")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else base / "figures"
    out.mkdir(exist_ok=True)
    fig_a(base, out)
    fig_b(base, out)
    fig_c(base, out)
    print("figures ->", out)
    for f in sorted(out.iterdir()):
        print(" ", f.name)


if __name__ == "__main__":
    main()
