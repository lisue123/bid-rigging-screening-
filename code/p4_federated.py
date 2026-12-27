# -*- coding: utf-8 -*-
"""P4 联邦扩展实验
  A. 分片数量敏感性: K in {2,5,9,20,50,100} x {random-IID, by-buyer}, 一轮平均(one-shot parameter averaging)
  B. 非 IID 程度: Dirichlet(alpha in {0.1,0.5,1.0}) 标签偏斜分片, K=9
  C. 多轮 FedAvg: T in {1,5,20,50} 轮 x 本地 epoch E in {1,5}, by-buyer 分片
  D. 逐机构分片(>=5 训练行的机构各成一片 + 其余行成 rest 片)
  E. 敏感性: 仅用有 buyer_id 的训练行; 均衡机构组 K=9
一轮平均为各片局部 LogisticRegression 拟合值的样本量加权平均(非合并 MLE, 单类片跳过)。
复用 P3 特征(结构 B 组 7 维 + 图 3 维 + 语义质心 1 维), 时间 70/30 切分。
用法: python p4_federated.py <补数目录> --prefix 全量2025_chilecompra --outdir <输出>
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]


def open_csv(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def is_cluster(name):
    u = name.upper()
    return any(k in u for k in CLUSTER_KEYWORDS)


def canon(name):
    sides = [s.strip() for s in name.split("|") if s.strip()]
    return (sides[-1] if sides else name).upper()


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def lr_grad_step(X, yv, w, b, lr, l2=1e-4):
    p = sigmoid(X @ w + b)
    g = X.T @ (p - yv) / len(yv)
    w = w - lr * (g + l2 * w)
    b = b - lr * np.mean(p - yv)
    return w, b


def fedavg_multiround(shards, Xtr, ytr, rounds, local_epochs, lr=0.5):
    """真实多轮 FedAvg-LR(全批量梯度), 返回 (w, b)。"""
    d = Xtr.shape[1]
    w = np.zeros(d)
    b = 0.0
    for _ in range(rounds):
        w_acc, b_acc, wsum = np.zeros(d), 0.0, 0
        for sh in shards:
            ys = ytr[sh]
            if len(set(ys.tolist() if isinstance(ys, np.ndarray) else ys)) < 2:
                continue
            wl, bl = w.copy(), b
            for _ in range(local_epochs):
                wl, bl = lr_grad_step(Xtr[sh], ys, wl, bl, lr)
            wt = len(sh)
            w_acc += wl * wt
            b_acc += bl * wt
            wsum += wt
        if wsum == 0:
            break
        w, b = w_acc / wsum, b_acc / wsum
    return w, b


def one_round_fedavg(shards, Xtr, ytr):
    """One-shot FedAvg-style parameter averaging: each shard with both classes fits a
    local logistic regression, and the server returns the shard-size-weighted average
    of the local parameter vectors. This is an average of local minimizers, NOT the
    pooled maximum-likelihood fit; single-class shards are skipped (no finite local
    MLE) and their rows contribute nothing.

    Returns (w, b, info) where info reports how many shards / rows / positives
    actually entered the average."""
    coef_acc, inter_acc, wsum = None, None, 0.0
    n_used = 0
    rows_used = 0
    pos_used = 0
    skipped_single = 0
    rows_skipped = 0
    for sh in shards:
        ys = ytr[sh]
        if len(set(ys)) < 2:
            skipped_single += 1
            rows_skipped += len(sh)
            continue
        m = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
        m.fit(Xtr[sh], ys)
        wt = len(sh)
        n_used += 1
        rows_used += len(sh)
        pos_used += int(ys.sum())
        coef_acc = m.coef_.ravel().copy() * wt if coef_acc is None else coef_acc + m.coef_.ravel() * wt
        inter_acc = float(m.intercept_[0]) * wt if inter_acc is None else inter_acc + float(m.intercept_[0]) * wt
        wsum += wt
    info = dict(n_shards_passed=int(len(shards)), n_shards_used=n_used,
                n_shards_skipped_single_class=skipped_single,
                rows_used=int(rows_used), rows_skipped=int(rows_skipped),
                pos_used=int(pos_used), rows_total=int(len(ytr)), pos_total=int(ytr.sum()))
    return coef_acc / wsum, inter_acc / wsum, info


def dirichlet_shards(ytr, K, alpha, rng):
    """按标签比例 Dirichlet 分配(标签偏斜非 IID): 各类内按比例确定切分位置。"""
    shards = [[] for _ in range(K)]
    for cls in (1, 0):
        idx = rng.permutation(np.where(ytr == cls)[0])
        p = rng.dirichlet([alpha] * K)
        cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
        for k, part in enumerate(np.split(idx, cuts)):
            shards[k].extend(part.tolist())
    return [np.array(sorted(s)) for s in shards]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--prefix", default="全量2025_chilecompra")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    results = {}

    # ---------- 加载(同 P3) ----------
    procs = list(csv.DictReader(open_csv(base / args.prefix / "processes.csv.gz")))
    bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_csv(base / args.prefix / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    n = len(procs)
    split = int(n * 0.7)

    part_hist, win_hist, buyer_hist = defaultdict(int), defaultdict(int), defaultdict(int)
    rows, texts, labels, buyers_tr = [], [], [], []
    pair_hist = defaultdict(int)
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        nb = len(names) or max(int(p["n_bidders"]), 1)
        parts = [part_hist[x] for x in names] or [0]
        wr = [(win_hist[x] / part_hist[x]) if part_hist[x] else 0.0 for x in names]
        max_pair = 0
        sum_pair = 0
        npair = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                sum_pair += c
                npair += 1
                if c > max_pair:
                    max_pair = c
        n_cluster = sum(1 for x in names if is_cluster(x))
        rows.append(dict(
            n_bidders=float(nb),
            mean_part=float(np.mean(parts)) if parts else 0.0,
            max_part=float(np.max(parts)) if parts else 0.0,
            mean_winrate=float(np.mean(wr)) if wr else 0.0,
            max_pair=float(max_pair),
            mean_pair=float(sum_pair / npair) if npair else 0.0,
            buyer_procs=float(buyer_hist.get(p["buyer_id"], 0)),
        ))
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        labels.append(1 if n_cluster >= 1 else 0)
        buyers_tr.append(p["buyer_id"])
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
    y = np.array(labels)
    print(f"loaded n={n} pos={int(y.sum())} split={split}")

    # 图嵌入(仅训练段同现网络, 同 P3)
    node_ids = {}
    pair_local = defaultdict(float)
    for p in procs[:split]:
        names = bids_by_proc.get(p["ocid"], [])
        cn = [canon(x) for x in names]
        for i in range(len(cn)):
            if cn[i] not in node_ids:
                node_ids[cn[i]] = len(node_ids)
            for j in range(i + 1, len(cn)):
                if cn[j] not in node_ids:
                    node_ids[cn[j]] = len(node_ids)
                pair_local[tuple(sorted((node_ids[cn[i]], node_ids[cn[j]])))] += 1.0
    V = len(node_ids)
    r_idx, c_idx, vals = [], [], []
    for (a, b), w in pair_local.items():
        r_idx.append(a); c_idx.append(b); vals.append(w)
        r_idx.append(b); c_idx.append(a); vals.append(w)
    A = csr_matrix((vals, (r_idx, c_idx)), shape=(V, V))
    U, s, _ = svds(A.astype(float), k=32,
                   v0=np.random.default_rng(0).standard_normal(V))
    emb = normalize(U * np.sqrt(s))

    graph_feats = []
    for p in procs:
        names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
        idxs = [node_ids[x] for x in names if x in node_ids]
        if idxs:
            E = emb[idxs]
            graph_feats.append([float(np.linalg.norm(E.mean(axis=0))),
                                float(E.max(axis=0).mean()),
                                float(np.mean([np.dot(E[i], E[j]) for i in range(len(E))
                                               for j in range(i + 1, len(E))])) if len(E) > 1 else 0.0])
        else:
            graph_feats.append([0.0, 0.0, 0.0])
    G = np.array(graph_feats)

    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xtr_txt = vec.fit_transform(texts[:split])
    Xte_txt = vec.transform(texts[split:])
    pos_tr = y[:split] == 1
    centroid = np.asarray(Xtr_txt[pos_tr].mean(axis=0))
    cn = centroid / (np.linalg.norm(centroid) + 1e-9)
    sem = np.concatenate([
        np.asarray(normalize(Xtr_txt) @ cn.T).ravel(),
        np.asarray(normalize(Xte_txt) @ cn.T).ravel()]).reshape(-1, 1)

    num_keys = ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair",
                "mean_pair", "buyer_procs"]
    X_num = np.array([[r[k] for k in num_keys] for r in rows], dtype=float)
    scaler = StandardScaler()
    X_num[:split] = scaler.fit_transform(X_num[:split])
    X_num[split:] = scaler.transform(X_num[split:])
    Gs = StandardScaler().fit(G[:split])
    G_all = Gs.transform(G)
    Xtr = np.hstack([X_num[:split], G_all[:split], sem[:split]])
    Xte = np.hstack([X_num[split:], G_all[split:], sem[split:]])
    ytr, yte = y[:split], y[split:]
    print(f"features: Xtr={Xtr.shape} Xte={Xte.shape}")
    results["feature_config"] = dict(
        n_columns=int(Xtr.shape[1]),
        columns=["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair",
                 "mean_pair", "buyer_procs", "g_norm_mean", "g_dim_max_mean", "g_cos_mean", "sem_anchor"],
        n_zero_variance_columns=int((Xtr.std(0) == 0).sum()),
        zero_variance_columns=[str(c) for c, s in zip(
            ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair", "mean_pair",
             "buyer_procs", "g_norm_mean", "g_dim_max_mean", "g_cos_mean", "sem_anchor"],
            Xtr.std(0)) if s == 0])

    # 集中式基线
    cen = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    cen.fit(Xtr, ytr)
    pr_cen = cen.predict_proba(Xte)[:, 1]
    cen_auc = roc_auc_score(yte, pr_cen)
    cen_ap = average_precision_score(yte, pr_cen)
    results["centralized"] = dict(auc=round(cen_auc, 4), ap=round(cen_ap, 4))
    print("centralized:", results["centralized"])

    # by-buyer 分片(P3 M4 同款: 8 大买家 + 其余)
    shard_map = defaultdict(list)
    for i, b in enumerate(buyers_tr[:split]):
        if b:
            shard_map[b].append(i)
    top_buyers = sorted(shard_map, key=lambda b: -len(shard_map[b]))[:8]
    buyer_shards = [shard_map[b] for b in top_buyers]
    buyer_shards.append([i for i in range(split) if buyers_tr[i] not in set(top_buyers)])
    buyer_shards = [np.array(s) for s in buyer_shards]

    rng = np.random.default_rng(42)

    def ev(w, b):
        pr = sigmoid(Xte @ w + b)
        return round(float(roc_auc_score(yte, pr)), 4), round(float(average_precision_score(yte, pr)), 4)

    def aucap(w, b, info, **extra):
        d = dict(zip(("auc", "ap"), ev(w, b)))
        d["coverage"] = info
        d.update(extra)
        return d

    # ---------- A. 分片数量敏感性 ----------
    expA = {}
    for K in (2, 5, 9, 20, 50, 100):
        perm = rng.permutation(split)
        idx_shards = [np.array(a) for a in np.array_split(perm, K)]
        w, b, info = one_round_fedavg(idx_shards, Xtr, ytr)
        expA[f"random_K{K}"] = aucap(w, b, info)
        if K == 9:
            w, b, info = one_round_fedavg(buyer_shards, Xtr, ytr)
            rest_idx = buyer_shards[-1]
            expA["bybuyer_K9"] = aucap(
                w, b, info,
                shard_sizes=[int(len(s)) for s in buyer_shards],
                rest_share=round(float(len(rest_idx) / split), 4),
                rest_pos_share=round(float(ytr[rest_idx].sum() / ytr.sum()), 4),
                rows_without_buyer=int(sum(1 for x in buyers_tr[:split] if not x)))
    results["A_shard_count"] = expA
    print("A:", {k: (v["auc"], v["ap"], v["coverage"]["n_shards_used"], v["coverage"]["rows_used"]) for k, v in expA.items()})

    # ---------- B. Dirichlet 非 IID ----------
    expB = {}
    for alpha in (0.1, 0.5, 1.0):
        r2 = np.random.default_rng(7)
        sh_all = dirichlet_shards(ytr, 9, alpha, r2)
        sh = [s for s in sh_all if len(s) > 10]
        w, b, info = one_round_fedavg(sh, Xtr, ytr)
        expB[f"dirichlet_a{alpha}"] = aucap(
            w, b, info, n_shards=len(sh), n_shards_nominal=9,
            min_shard=min(len(s) for s in sh),
            filter_rule="shards with <=10 rows are dropped before fitting")
    w, b, info = one_round_fedavg(buyer_shards, Xtr, ytr)
    expB["bybuyer_K9"] = aucap(w, b, info, n_shards=9,
                               min_shard=min(len(s) for s in buyer_shards))
    results["B_noniid"] = expB
    print("B:", {k: (v["auc"], v["ap"], v.get("n_shards")) for k, v in expB.items()})

    # ---------- D. 逐机构分片 (每个买方机构独立一分片, 最现实也最碎片化的设定) ----------
    agency_shards = [np.array(s) for s in shard_map.values() if len(s) >= 5]
    small = [i for i in range(split) if i not in set().union(*[set(s.tolist()) for s in agency_shards])] if agency_shards else []
    w, b, info = one_round_fedavg(agency_shards + [np.array(small)], Xtr, ytr)
    results["D_per_agency"] = dict(
        auc_ap=dict(zip(("auc", "ap"), ev(w, b))),
        n_agency_shards=len(agency_shards),
        n_rest=1 if small else 0,
        n_shards=len(agency_shards) + (1 if small else 0),
        n_shards_both_classes=int(sum(1 for s in agency_shards if len(set(ytr[s].tolist())) >= 2)),
        n_shards_used=int(info["n_shards_used"]),
        rows_used=int(info["rows_used"]),
        rows_skipped=int(info["rows_skipped"]),
        pos_used=int(info["pos_used"]),
        pos_total=int(info["pos_total"]),
        rows_without_buyer=int(sum(1 for x in buyers_tr[:split] if not x)),
        split=split,
        min_shard=min(len(s) for s in agency_shards) if agency_shards else 0)
    print("D:", results["D_per_agency"])

    # ---------- E. 敏感性: 只用在快照中有 buyer_id 的训练行; 以及均衡机构组 ----------
    ident = np.array([i for i in range(split) if buyers_tr[i]])
    Xid, yid = Xtr[ident], ytr[ident]
    cen_id = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    cen_id.fit(Xid, yid)
    pr_id = cen_id.predict_proba(Xte)[:, 1]
    sm = defaultdict(list)
    for k, i in enumerate(ident):
        sm[buyers_tr[i]].append(k)
    top8_id = sorted(sm, key=lambda b: -len(sm[b]))[:8]
    sh_id = [np.array(sm[b]) for b in top8_id]
    rest_id = np.array([k for k, i in enumerate(ident) if buyers_tr[i] not in set(top8_id)])
    sh_id.append(rest_id)
    w, b, info = one_round_fedavg(sh_id, Xid, yid)
    pr_id_fed = sigmoid(Xte @ w + b)
    # balanced agency groups via greedy longest-processing-time packing over whole agencies
    load = [0] * 9
    groups = [[] for _ in range(9)]
    for bname, rows in sorted(sm.items(), key=lambda kv: -len(kv[1])):
        k = int(np.argmin(load))
        groups[k].extend(rows)
        load[k] += len(rows)
    grp_shards = [np.array(g) for g in groups]
    w2, b2, info2 = one_round_fedavg(grp_shards, Xid, yid)
    results["E_sensitivity"] = dict(
        identified_buyer=dict(
            n_train_rows=int(len(ident)), n_train_pos=int(yid.sum()),
            rows_without_buyer=int(split - len(ident)),
            distinct_buyers=int(len(sm)),
            centralized=dict(auc=round(float(roc_auc_score(yte, pr_id)), 4),
                             ap=round(float(average_precision_score(yte, pr_id)), 4)),
            bybuyer_top8_rest=dict(
                auc=round(float(roc_auc_score(yte, pr_id_fed)), 4),
                ap=round(float(average_precision_score(yte, pr_id_fed)), 4),
                coverage=info,
                shard_sizes=[int(len(s)) for s in sh_id],
                rest_share=round(float(len(rest_id) / len(ident)), 4),
                rest_pos_share=round(float(yid[rest_id].sum() / yid.sum()), 4)),
            balanced_agency_groups_K9=dict(
                auc=round(float(roc_auc_score(yte, sigmoid(Xte @ w2 + b2))), 4),
                ap=round(float(average_precision_score(yte, sigmoid(Xte @ w2 + b2))), 4),
                coverage=info2, shard_sizes=[int(x) for x in load],
                n_agencies_per_shard=[len(g) for g in groups])))
    print("E:", json.dumps(results["E_sensitivity"], ensure_ascii=False))

    # ---------- C. 多轮 FedAvg x 本地 epoch ----------
    expC = {}
    for T in (1, 5, 20, 50):
        for E in (1, 5):
            w, b = fedavg_multiround(buyer_shards, Xtr, ytr, rounds=T, local_epochs=E)
            expC[f"T{T}_E{E}"] = dict(zip(("auc", "ap"), ev(w, b)))
    results["C_multiround"] = expC
    print("C:", expC)

    (out / "p4_federated_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", out / "p4_federated_results.json")


if __name__ == "__main__":
    main()
