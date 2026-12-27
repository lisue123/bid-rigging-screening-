# -*- coding: utf-8 -*-
"""P9 补充显著性检验 (R1 第二轮补强): 为三组关键对比补配对 bootstrap 区间。

  C1  主配置 (structural+graph, GBT, 5-seed ensemble) vs 线性融合
      (structural + category anchor + 50k TF-IDF, LR, 5-seed ensemble)
  C2  逐机构联邦 (one-shot local-fit averaging, 942 机构片 + rest) vs 集中式 LR (11 维)
  C3  均衡九组 (仅 buyer_id 可识别训练行, 整机构贪心打包) vs 同子样本集中式 LR
  C4  (附) top-8 买家 + rest vs 同子样本集中式 LR

特征、切分、随机种子与 p2/p4/p6 完全一致; 每个对比独立 B=1000 次配对重采样
(rng(0)), 报告 ΔAP 与 ΔAUC 的点估计、95% 百分位区间、双侧与单侧 p。
用法: python p9_extra_significance.py <补数目录> --prefix 全量2025_chilecompra --outdir <输出>
"""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack as sphstack
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
SEEDS = [42, 1, 7, 13, 2026]


def open_csv(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def canon(name):
    sides = [s.strip() for s in name.split("|") if s.strip()]
    return (sides[-1] if sides else name).upper()


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def build_graph(procs, bids_by_proc, train_idx):
    node_ids = {}
    pair_local = defaultdict(float)
    for i in train_idx:
        cn = [canon(x) for x in bids_by_proc.get(procs[i]["ocid"], [])]
        for a in range(len(cn)):
            if cn[a] not in node_ids:
                node_ids[cn[a]] = len(node_ids)
            for b in range(a + 1, len(cn)):
                if cn[b] not in node_ids:
                    node_ids[cn[b]] = len(node_ids)
                pair_local[tuple(sorted((node_ids[cn[a]], node_ids[cn[b]])))] += 1.0
    V = len(node_ids)
    r, c, v = [], [], []
    for (a, b), w in pair_local.items():
        r += [a, b]
        c += [b, a]
        v += [w, w]
    A = csr_matrix((v, (r, c)), shape=(V, V))
    U, s, _ = svds(A.astype(float), k=32, v0=np.random.default_rng(0).standard_normal(V))
    emb = normalize(U * np.sqrt(s))
    gf = []
    for p in procs:
        names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
        idxs = [node_ids[x] for x in names if x in node_ids]
        if idxs:
            E = emb[idxs]
            gf.append([float(np.linalg.norm(E.mean(axis=0))),
                       float(E.max(axis=0).mean()),
                       float(np.mean([np.dot(E[i], E[j]) for i in range(len(E))
                                      for j in range(i + 1, len(E))])) if len(E) > 1 else 0.0])
        else:
            gf.append([0.0, 0.0, 0.0])
    return np.array(gf)


def one_round_fedavg(shards, Xtr, ytr):
    coef_acc, inter_acc, wsum = None, None, 0.0
    n_used = 0
    for sh in shards:
        ys = ytr[sh]
        if len(set(ys.tolist())) < 2:
            continue
        m = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
        m.fit(Xtr[sh], ys)
        wt = len(sh)
        n_used += 1
        coef_acc = m.coef_.ravel().copy() * wt if coef_acc is None else coef_acc + m.coef_.ravel() * wt
        inter_acc = float(m.intercept_[0]) * wt if inter_acc is None else inter_acc + float(m.intercept_[0]) * wt
        wsum += wt
    return coef_acc / wsum, inter_acc / wsum, n_used


def paired_boot(y, a, b, rng, B=1000):
    """a, b 为两条评分; 返回 Δ=a-b 的 AP 与 AUC 配对 bootstrap 结果。"""
    ap_d, auc_d = [], []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        ap_d.append(average_precision_score(y[idx], a[idx])
                    - average_precision_score(y[idx], b[idx]))
        if 0 < y[idx].sum() < len(idx):
            auc_d.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    def summ(obs, d):
        d = np.asarray(d)
        return dict(point=round(float(obs), 4),
                    ci95=[round(float(np.percentile(d, 2.5)), 4),
                          round(float(np.percentile(d, 97.5)), 4)],
                    p_two_sided=round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4),
                    p_one_sided=round(float((d <= 0).mean()), 4))
    return dict(
        delta_ap=summ(average_precision_score(y, a) - average_precision_score(y, b), ap_d),
        delta_auc=summ(roc_auc_score(y, a) - roc_auc_score(y, b), auc_d),
        ap_a=round(float(average_precision_score(y, a)), 4),
        ap_b=round(float(average_precision_score(y, b)), 4),
        auc_a=round(float(roc_auc_score(y, a)), 4),
        auc_b=round(float(roc_auc_score(y, b)), 4),
        n_test=int(len(y)), n_boot=int(B), seed=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--prefix", default="全量2025_chilecompra")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)

    procs = list(csv.DictReader(open_csv(base / args.prefix / "processes.csv.gz")))
    bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_csv(base / args.prefix / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    n = len(procs); split = int(n * 0.7)

    part_hist, win_hist, buyer_hist, pair_hist = (defaultdict(int) for _ in range(4))
    rows, texts, labels, buyers_all = [], [], [], []
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        nb = len(names) or max(int(p["n_bidders"]), 1)
        parts = [part_hist[x] for x in names] or [0]
        wr = [(win_hist[x] / part_hist[x]) if part_hist[x] else 0.0 for x in names]
        max_pair = sum_pair = npair = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                sum_pair += c; npair += 1; max_pair = max(max_pair, c)
        rows.append(dict(n_bidders=float(nb),
                         mean_part=float(np.mean(parts)) if parts else 0.0,
                         max_part=float(np.max(parts)) if parts else 0.0,
                         mean_winrate=float(np.mean(wr)) if wr else 0.0,
                         max_pair=float(max_pair),
                         mean_pair=float(sum_pair / npair) if npair else 0.0,
                         buyer_procs=float(buyer_hist.get(p["buyer_id"], 0))))
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        labels.append(1 if any(x and any(k in x.upper() for k in CLUSTER_KEYWORDS)
                               for x in names) else 0)
        buyers_all.append(p["buyer_id"])
        winners = winner_by_proc.get(p["ocid"], set())
        for x in names:
            part_hist[x] += 1
            if x in winners:
                win_hist[x] += 1
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair_hist[tuple(sorted((names[i], names[j])))] += 1
        if p["buyer_id"]:
            buyer_hist[p["buyer_id"]] += 1
    y = np.array(labels); ytr, yte = y[:split], y[split:]
    print(f"loaded n={n} pos={int(y.sum())} test_pos={int(yte.sum())}")

    num_keys = ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair",
                "mean_pair", "buyer_procs"]
    X_num = np.array([[r[k] for k in num_keys] for r in rows], dtype=float)
    sc = StandardScaler(); X_num[:split] = sc.fit_transform(X_num[:split])
    X_num[split:] = sc.transform(X_num[split:])

    G = build_graph(procs, bids_by_proc, range(split))
    Gs = StandardScaler().fit(G[:split]); G_all = Gs.transform(G)

    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xtr_txt = vec.fit_transform(texts[:split]); Xte_txt = vec.transform(texts[split:])
    pos_tr = ytr == 1
    cn = np.asarray(Xtr_txt[pos_tr].mean(axis=0)); cn = cn / (np.linalg.norm(cn) + 1e-9)
    sem = np.concatenate([np.asarray(normalize(Xtr_txt) @ cn.T).ravel(),
                          np.asarray(normalize(Xte_txt) @ cn.T).ravel()]).reshape(-1, 1)

    # ---------- C1: GBT 主配置 vs LR 融合 ----------
    Xg_tr = np.hstack([X_num[:split], G_all[:split]])
    Xg_te = np.hstack([X_num[split:], G_all[split:]])
    p_gbt = np.zeros(len(yte))
    for sd in SEEDS:
        m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
        m.fit(Xg_tr, ytr)
        p_gbt += m.predict_proba(Xg_te)[:, 1]
    p_gbt /= len(SEEDS)

    Xlr_tr = sphstack([csr_matrix(np.hstack([X_num[:split], sem[:split]])), Xtr_txt])
    Xlr_te = sphstack([csr_matrix(np.hstack([X_num[split:], sem[split:]])), Xte_txt])
    p_lr = np.zeros(len(yte))
    for sd in SEEDS:
        m = LogisticRegression(C=1.0, max_iter=2000, random_state=sd, solver="liblinear")
        m.fit(Xlr_tr, ytr)
        p_lr += m.predict_proba(Xlr_te)[:, 1]
    p_lr /= len(SEEDS)

    R = {}
    R["C1_primary_gbt_vs_lr_fusion"] = paired_boot(yte, p_gbt, p_lr, np.random.default_rng(0))
    print("C1:", R["C1_primary_gbt_vs_lr_fusion"]["delta_ap"], R["C1_primary_gbt_vs_lr_fusion"]["delta_auc"])

    # ---------- 联邦特征 (7 结构 + 3 图 + 1 语义) ----------
    Xtr = np.hstack([X_num[:split], G_all[:split], sem[:split]])
    Xte = np.hstack([X_num[split:], G_all[split:], sem[split:]])

    cen = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    cen.fit(Xtr, ytr)
    pr_cen = cen.predict_proba(Xte)[:, 1]

    buyers_tr = buyers_all[:split]
    shard_map = defaultdict(list)
    for i, b in enumerate(buyers_tr):
        if b:
            shard_map[b].append(i)
    top_buyers = sorted(shard_map, key=lambda b: -len(shard_map[b]))[:8]
    buyer_shards = [np.array(shard_map[b]) for b in top_buyers]
    buyer_shards.append(np.array([i for i in range(split) if buyers_tr[i] not in set(top_buyers)]))

    agency_shards = [np.array(s) for s in shard_map.values() if len(s) >= 5]
    used = set().union(*[set(s.tolist()) for s in agency_shards])
    small = np.array([i for i in range(split) if i not in used])
    w, b, n_used = one_round_fedavg(agency_shards + [small], Xtr, ytr)
    pr_agency = sigmoid(Xte @ w + b)
    R["C2_per_agency_vs_centralized"] = paired_boot(yte, pr_agency, pr_cen, np.random.default_rng(0))
    R["C2_per_agency_vs_centralized"]["n_shards_used"] = int(n_used)
    print("C2:", R["C2_per_agency_vs_centralized"]["delta_ap"], R["C2_per_agency_vs_centralized"]["delta_auc"])

    # 仅 buyer_id 可识别训练行: 集中式 vs 均衡九组 vs top8+rest
    ident = np.array([i for i in range(split) if buyers_tr[i]])
    Xid, yid = Xtr[ident], ytr[ident]
    cen_id = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    cen_id.fit(Xid, yid)
    pr_id = cen_id.predict_proba(Xte)[:, 1]

    sm = defaultdict(list)
    for k, i in enumerate(ident):
        sm[buyers_tr[i]].append(k)
    load = [0] * 9
    groups = [[] for _ in range(9)]
    for bname, rws in sorted(sm.items(), key=lambda kv: -len(kv[1])):
        k = int(np.argmin(load))
        groups[k].extend(rws)
        load[k] += len(rws)
    w2, b2, n_used2 = one_round_fedavg([np.array(g) for g in groups], Xid, yid)
    pr_bal = sigmoid(Xte @ w2 + b2)
    R["C3_balanced_agency_groups_K9_vs_centralized"] = paired_boot(yte, pr_bal, pr_id, np.random.default_rng(0))
    R["C3_balanced_agency_groups_K9_vs_centralized"]["n_train_rows"] = int(len(ident))
    print("C3:", R["C3_balanced_agency_groups_K9_vs_centralized"]["delta_ap"],
          R["C3_balanced_agency_groups_K9_vs_centralized"]["delta_auc"])

    top8_id = sorted(sm, key=lambda b: -len(sm[b]))[:8]
    sh_id = [np.array(sm[b]) for b in top8_id]
    rest_id = np.array([k for k, i in enumerate(ident) if buyers_tr[i] not in set(top8_id)])
    sh_id.append(rest_id)
    w3, b3, n_used3 = one_round_fedavg(sh_id, Xid, yid)
    pr_top8 = sigmoid(Xte @ w3 + b3)
    R["C4_top8_rest_vs_centralized_identified"] = paired_boot(yte, pr_top8, pr_id, np.random.default_rng(0))
    print("C4:", R["C4_top8_rest_vs_centralized_identified"]["delta_ap"],
          R["C4_top8_rest_vs_centralized_identified"]["delta_auc"])

    R["meta"] = dict(
        test_rows=int(len(yte)), test_pos=int(yte.sum()), split=int(split),
        seeds=SEEDS, n_boot=1000, rng_seed=0,
        note=("Paired bootstrap resamples test tenders with replacement (tender level, same "
              "scheme as E5); p_two_sided = 2*min(P(d<=0),P(d>=0)) capped at 1; "
              "clusters are not resampled and only three sanctioned firms have test-segment "
              "presence, so intervals are optimistic bounds."),
        delta_definition="model A minus model B; AP is average precision, AUC is ROC-AUC")
    (out / "p9_extra_significance.json").write_text(
        json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", out / "p9_extra_significance.json")


if __name__ == "__main__":
    main()