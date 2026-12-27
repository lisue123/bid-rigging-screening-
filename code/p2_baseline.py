# -*- coding: utf-8 -*-
"""P2 公开侧基线：结构特征 + 招标侧语义特征 -> 集群参与弱监督筛查。

两种评测设定:
  B(泛化模式, 主实验): 不含任何集群身份特征(n_cluster/cluster_share), 只用
      供应商历史统计/同现/买家历史/招标侧语义 -> 预测集群公司参与的项目。
      检验围标模式能否泛化到名单之外, 是论文的真正贡献点。
  A(参照上界): 加入 cluster_share(招标时点已知官方名单的筛查模式), 作为上限参照。
防泄漏: 历史特征严格 shift; TF-IDF 与语义质心只在训练段(前70%)拟合; 时间切分 70/30。
用法: python p2_baseline.py <补数目录> --prefix 全量2025_chilecompra --outdir <输出>
"""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack as sphstack, vstack as spvstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]


def open_csv(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def is_cluster(name):
    u = name.upper()
    return any(k in u for k in CLUSTER_KEYWORDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--prefix", default="全量2025_chilecompra")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 7, 13, 2026])
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)

    # ---------- 加载 ----------
    procs = []
    with open_csv(base / args.prefix / "processes.csv.gz") as f:
        procs = list(csv.DictReader(f))
    bids_by_proc = defaultdict(list)
    winner_by_proc = defaultdict(set)
    with open_csv(base / args.prefix / "bids.csv.gz") as f:
        for r in csv.DictReader(f):
            bids_by_proc[r["ocid"]].append(r["tenderer_name"])
            if r["is_winner"] == "1":
                winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    print(f"processes={len(procs)}")

    # ---------- 单遍构建: 历史特征(shift) + 标签 + 文本 ----------
    part_hist = defaultdict(int)
    win_hist = defaultdict(int)
    pair_hist = defaultdict(int)
    buyer_hist = defaultdict(int)
    rows, texts, labels, ocids = [], [], [], []
    for p in procs:
        ocid = p["ocid"]
        names = bids_by_proc.get(ocid, [])
        n = len(names) or max(int(p["n_bidders"]), 1)
        parts = [part_hist[nm] for nm in names] or [0]
        win_rates = [(win_hist[nm] / part_hist[nm]) if part_hist[nm] else 0.0
                     for nm in names]
        max_pair = 0
        pair_vals = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                pair_vals.append(c)
                if c > max_pair:
                    max_pair = c
        mean_pair = float(np.mean(pair_vals)) if pair_vals else 0.0
        n_cluster = sum(1 for nm in names if is_cluster(nm))
        rows.append(dict(
            n_bidders=float(n),
            mean_part=float(np.mean(parts)) if parts else 0.0,
            max_part=float(np.max(parts)) if parts else 0.0,
            mean_winrate=float(np.mean(win_rates)) if win_rates else 0.0,
            max_pair=float(max_pair),
            mean_pair=mean_pair,
            n_cluster=float(n_cluster),
            cluster_share=n_cluster / max(n, 1),
            buyer_procs=float(buyer_hist.get(p["buyer_id"], 0)),
        ))
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        labels.append(1 if n_cluster >= 1 else 0)
        ocids.append(ocid)
        # 历史更新(当前项目结束之后)
        winners = winner_by_proc.get(ocid, set())
        for nm in names:
            part_hist[nm] += 1
            if nm in winners:
                win_hist[nm] += 1
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair_hist[tuple(sorted((names[i], names[j])))] += 1
        if p["buyer_id"]:
            buyer_hist[p["buyer_id"]] += 1

    y = np.array(labels)
    split = int(len(y) * 0.7)
    print(f"positive={int(y.sum())}/{len(y)}; train={split} test={len(y)-split}; "
          f"train_pos={int(y[:split].sum())} test_pos={int(y[split:].sum())}")

    num_all = ["n_bidders", "mean_part", "max_part", "mean_winrate",
               "max_pair", "mean_pair", "n_cluster", "cluster_share", "buyer_procs"]
    num_B = [k for k in num_all if k not in ("n_cluster", "cluster_share")]
    X_all = np.array([[r[k] for k in num_all] for r in rows], dtype=float)
    scaler = StandardScaler()
    X_all[:split] = scaler.fit_transform(X_all[:split])
    X_all[split:] = scaler.transform(X_all[split:])
    idx_B = [num_all.index(k) for k in num_B]
    X_num_B = X_all[:, idx_B]

    # 语义: TF-IDF 只在训练段拟合; 质心只用训练段正样本
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5,
                          sublinear_tf=True)
    Xtr_txt = vec.fit_transform(texts[:split])
    Xte_txt = vec.transform(texts[split:])
    pos_tr = y[:split] == 1
    centroid = np.asarray(Xtr_txt[pos_tr].mean(axis=0))
    cn = centroid / (np.linalg.norm(centroid) + 1e-9)
    Xtr_txt_n = normalize(Xtr_txt)
    Xte_txt_n = normalize(Xte_txt)
    sem_tr = np.asarray(Xtr_txt_n @ cn.T).ravel().reshape(-1, 1)
    sem_te = np.asarray(Xte_txt_n @ cn.T).ravel().reshape(-1, 1)

    X_B_tr = np.hstack([X_num_B[:split], sem_tr])
    X_B_te = np.hstack([X_num_B[split:], sem_te])
    X_A_tr = np.hstack([X_all[:split], sem_tr])
    X_A_te = np.hstack([X_all[split:], sem_te])
    X_B_full_tr = sphstack([csr_matrix(X_B_tr), Xtr_txt])
    X_B_full_te = sphstack([csr_matrix(X_B_te), Xte_txt])

    ytr, yte = y[:split], y[split:]
    results = {"setting_B_generalization": {}, "setting_A_reference": {},
               "split": dict(train=split, test=len(y) - split,
                             positives=int(y.sum()),
                             train_pos=int(ytr.sum()), test_pos=int(yte.sum()))}

    def evaluate(tag, Xtr, Xte, model_kind):
        aucs, aps, f1s = [], [], []
        for seed in args.seeds:
            if model_kind.startswith("lr"):
                clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed,
                                         solver="liblinear")
            else:
                clf = HistGradientBoostingClassifier(random_state=seed, max_iter=300)
            clf.fit(Xtr, ytr)
            proba = clf.predict_proba(Xte)[:, 1]
            aucs.append(roc_auc_score(yte, proba))
            aps.append(average_precision_score(yte, proba))
            f1s.append(f1_score(yte, (proba >= 0.5).astype(int)))
        results[tag][model_kind] = dict(
            auc=f"{np.mean(aucs):.3f}±{np.std(aucs):.3f}",
            ap=f"{np.mean(aps):.3f}±{np.std(aps):.3f}",
            f1=f"{np.mean(f1s):.3f}±{np.std(f1s):.3f}",
            auc_mean=float(np.mean(aucs)), auc_std=float(np.std(aucs)),
            ap_mean=float(np.mean(aps)), ap_std=float(np.std(aps)))
        print(tag, model_kind, results[tag][model_kind])

    # B: 泛化模式
    evaluate("setting_B_generalization", X_B_tr, X_B_te, "gbdt")
    evaluate("setting_B_generalization", X_B_full_tr, X_B_full_te, "lr")
    # 消融: 仅结构 / 仅文本
    evaluate("setting_B_generalization", X_num_B[:split], X_num_B[split:], "gbdt_struct_only")
    evaluate("setting_B_generalization", Xtr_txt, Xte_txt, "lr_tfidf_only")
    # A: 参照上界(含身份特征)
    evaluate("setting_A_reference", X_A_tr, X_A_te, "gbdt")

    # precision@k: B 泛化 lr, 五个种子分别拟合再取均值±标准差, 并报种子集成(概率平均)
    topk_seeds = []
    proba_acc = None
    for seed in args.seeds:
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed,
                                 solver="liblinear")
        clf.fit(X_B_full_tr, ytr)
        proba = clf.predict_proba(X_B_full_te)[:, 1]
        proba_acc = proba if proba_acc is None else proba_acc + proba
        order = np.argsort(-proba)
        topk_seeds.append({k: float(yte[order[:k]].mean()) for k in (50, 100, 500)})
    proba_ens = proba_acc / len(args.seeds)
    order = np.argsort(-proba_ens)
    topk = {f"p@{k}": round(float(yte[order[:k]].mean()), 4) for k in (50, 100, 500)}
    topk_std = {f"p@{k}": round(float(np.std([d[k] for d in topk_seeds])), 4)
                for k in (50, 100, 500)}
    results["precision_at_k_B"] = topk
    results["precision_at_k_B_seed_std"] = topk_std
    results["precision_at_k_B_seed_mean"] = {
        f"p@{k}": round(float(np.mean([d[k] for d in topk_seeds])), 4) for k in (50, 100, 500)}
    results["precision_at_k_B_ensemble_vs_seedmean_note"] = (
        "precision_at_k_B: 5-seed probability ensemble; seed_mean/seed_std: per-seed fits")
    results["feature_names_B"] = num_B
    results["base_rate_test"] = round(float(yte.mean()), 4)
    (out / "p2_baseline_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("p@k seed-mean:", results["precision_at_k_B_seed_mean"],
          "std:", topk_std, "ens:", topk, "base_rate:", results["base_rate_test"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
