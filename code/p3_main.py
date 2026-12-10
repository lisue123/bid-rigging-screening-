# -*- coding: utf-8 -*-
"""P3 主实验: 四模块
  M1 图特征: 投标人同现网络(仅训练段) truncated SVD 嵌入 -> 项目级图特征
  M2 强标签精评: 报告点名 OC(1358/1362) 子集评测
  M3 无监督对照: IsolationForest 异常分, 集群富集度
  M4 联邦对比: 按买家分片 FedAvg-LR vs 集中式 LR
防泄漏: 嵌入/质心/词表仅训练段; 历史特征 shift; 时间切分70/30。
用法: python p3_main.py <补数目录> --prefix 全量2025_chilecompra --outdir <输出>
"""
import argparse
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
OC_RE = re.compile(r"\b(\d{2,5}-\d{1,4}[- ](?:AG|SE|L[PEQ]?|LP|LE|L1|L122|L123)[A-Za-z]?\d{1,4})\b")
RUT_MAP = {"77.500.124-0": "PUBLICTRAIL"}


def open_csv(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def is_cluster(name):
    u = name.upper()
    return any(k in u for k in CLUSTER_KEYWORDS)


def canon(name):
    """OCDS '法定名 | 商用名' -> 取商用名侧规范化作节点id"""
    sides = [s.strip() for s in name.split("|") if s.strip()]
    pick = sides[-1] if sides else name
    return pick.upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--prefix", default="全量2025_chilecompra")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 7, 13, 2026])
    ap.add_argument("--emb-dim", type=int, default=32)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    results = {}

    # ---------- 加载 ----------
    procs = list(csv.DictReader(open_csv(base / args.prefix / "processes.csv.gz")))
    bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_csv(base / args.prefix / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    n = len(procs)
    split = int(n * 0.7)

    # ---------- 基础历史特征(shift) + 标签 ----------
    part_hist, win_hist, buyer_hist = defaultdict(int), defaultdict(int), defaultdict(int)
    rows, texts, labels, ocids = [], [], [], []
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
            n_cluster=float(n_cluster),
            cluster_share=n_cluster / max(nb, 1),
            buyer_procs=float(buyer_hist.get(p["buyer_id"], 0)),
        ))
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        labels.append(1 if n_cluster >= 1 else 0)
        ocids.append(p["ocid"])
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

    # ---------- M1 图嵌入(仅训练段同现网络) ----------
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
    U, s, _ = svds(A.astype(float), k=args.emb_dim,
                   v0=np.random.default_rng(0).standard_normal(V))
    emb = U * np.sqrt(s)  # 加权谱嵌入
    emb = normalize(emb)
    print(f"M1 graph: nodes={V} pairs={len(pair_local)} dim={emb.shape[1]}")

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

    # ---------- TF-IDF / 语义质心(训练段) ----------
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xtr_txt = vec.fit_transform(texts[:split])
    Xte_txt = vec.transform(texts[split:])
    pos_tr = y[:split] == 1
    centroid = np.asarray(Xtr_txt[pos_tr].mean(axis=0))
    cn = centroid / (np.linalg.norm(centroid) + 1e-9)
    sem_tr = np.asarray(normalize(Xtr_txt) @ cn.T).ravel().reshape(-1, 1)
    sem_te = np.asarray(normalize(Xte_txt) @ cn.T).ravel().reshape(-1, 1)

    num_all = ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair",
               "mean_pair", "n_cluster", "cluster_share", "buyer_procs"]
    num_B = [k for k in num_all if k not in ("n_cluster", "cluster_share")]
    X_all = np.array([[r[k] for k in num_all] for r in rows], dtype=float)
    scaler = StandardScaler()
    X_all[:split] = scaler.fit_transform(X_all[:split])
    X_all[split:] = scaler.transform(X_all[split:])
    iB = [num_all.index(k) for k in num_B]
    X_num_B = X_all[:, iB]

    Gs = StandardScaler().fit(G[:split])
    Gs_tr, Gs_te = Gs.transform(G[:split]), Gs.transform(G[split:])

    ytr, yte = y[:split], y[split:]

    def evalclf(Xtr, Xte, kind, seeds):
        aucs, aps = [], []
        for sd in seeds:
            if kind.startswith("lr"):
                m = LogisticRegression(C=1.0, max_iter=2000, random_state=sd, solver="liblinear")
            else:
                m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
            m.fit(Xtr, ytr)
            pr = m.predict_proba(Xte)[:, 1]
            aucs.append(roc_auc_score(yte, pr)); aps.append(average_precision_score(yte, pr))
        return np.mean(aucs), np.std(aucs), np.mean(aps), np.std(aps)

    # ---------- P3 评测: 结构 -> 结构+图 -> 结构+图+语义 ----------
    combos = {
        "struct": (np.hstack([X_num_B[:split], sem_tr]), np.hstack([X_num_B[split:], sem_te]), "gbdt"),
        "struct_graph": (np.hstack([X_num_B[:split], Gs_tr, sem_tr]),
                         np.hstack([X_num_B[split:], Gs_te, sem_te]), "gbdt"),
        "struct_graph_tfidf": None,  # 稀疏, 下面单独拼
    }
    results["p3_supervised"] = {}
    for tag, combo in combos.items():
        if combo is None:
            continue
        tr, te, kind = combo
        mu, sd, apm, apsd = evalclf(tr, te, kind, args.seeds)
        results["p3_supervised"][tag] = dict(auc=f"{mu:.3f}±{sd:.3f}", ap=f"{apm:.3f}±{apsd:.3f}")
        print(tag, results["p3_supervised"][tag])
    from scipy.sparse import hstack as sph
    XBfull_tr = sph([csr_matrix(np.hstack([X_num_B[:split], Gs_tr, sem_tr])), Xtr_txt])
    XBfull_te = sph([csr_matrix(np.hstack([X_num_B[split:], Gs_te, sem_te])), Xte_txt])
    mu, sd, apm, apsd = evalclf(XBfull_tr, XBfull_te, "lr", args.seeds)
    results["p3_supervised"]["struct_graph_tfidf"] = dict(auc=f"{mu:.3f}±{sd:.3f}", ap=f"{apm:.3f}±{apsd:.3f}")
    print("struct_graph_tfidf", results["p3_supervised"]["struct_graph_tfidf"])

    # ---------- M2 强标签精评: 报告点名OC ----------
    named = set()
    oc_pat = re.compile(r"\b(\d{2,6}-\d{1,4}[-\s]*[A-Z]{1,4}\s?\d{2,4})\b")
    for pdf in (base / "sanctions_sources").glob("*.pdf"):
        try:
            from pypdf import PdfReader
            t = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(pdf)).pages)
            for m in oc_pat.finditer(t):
                named.add(re.sub(r"\s+", "", m.group(1).upper()))
        except Exception:
            pass
    # 报告OC "org-itemTYPEYY" / "org-item-TYPEYY" -> ocid "ocds-70d2nz-org-item-TYPEYY"
    ocid_set = set(ocids)
    named_ocds = set()
    for o in named:
        m = re.match(r"^(\d{2,6})-(\d{1,4})[-\s]*([A-Z]{1,4})(\d{2,4})$", o)
        if not m:
            continue
        org, item, typ, yy = m.groups()
        pat = f"ocds-70d2nz-{org}-{item}-{typ}{yy}"
        if pat in ocid_set:
            named_ocds.add(pat)
    results["M2_strong_labels"] = dict(
        n_named_oc_extracted=len(named), n_matched_in_data=len(named_ocds),
        matched_sample=list(named_ocds)[:10])
    print("M2:", results["M2_strong_labels"]["n_named_oc_extracted"],
          "->", results["M2_strong_labels"]["n_matched_in_data"])
    if named_ocds:
        idx_named = [i for i, o in enumerate(ocids) if o in named_ocds]
        neg_pool = [i for i in range(n) if y[i] == 0]
        rng = np.random.default_rng(42)
        neg_sample = list(rng.choice(neg_pool, size=min(len(idx_named) * 20, len(neg_pool)), replace=False))
        sub = idx_named + neg_sample
        sub.sort()
        ysub = y[sub]
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
        clf.fit(XBfull_tr, ytr)
        pr_sub = clf.predict_proba(XBfull_te[[ocids[split:].index(o) for o in sub
                                              if o in ocids[split:]]])[:, 1] if False else None
        # 直接用全量特征行(需重算子集特征矩阵)
        rowsub_num = X_all[sub][:, iB]
        rowsub_g = Gs_tr if False else np.vstack([Gs_tr, Gs_te])[sub]
        sem_all = np.vstack([sem_tr, sem_te])
        rowsub_sem = sem_all[sub]
        Xsub = np.hstack([rowsub_num, rowsub_g, rowsub_sem])
        txt_all = spvstack([Xtr_txt, Xte_txt]) if False else None
        clf2 = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
        clf2.fit(np.hstack([X_num_B[:split], Gs_tr, sem_tr]), ytr)
        pr_sub = clf2.predict_proba(Xsub)[:, 1]
        results["M2_strong_labels"]["subset_auc"] = float(roc_auc_score(ysub, pr_sub))
        results["M2_strong_labels"]["subset_ap"] = float(average_precision_score(ysub, pr_sub))
        results["M2_strong_labels"]["n_pos"] = int(ysub.sum())
        print("M2 subset auc/ap:", results["M2_strong_labels"]["subset_auc"],
              results["M2_strong_labels"]["subset_ap"])

    # ---------- M3 无监督对照 ----------
    iso = IsolationForest(n_estimators=300, random_state=42,
                          contamination=float(y.mean()))
    iso.fit(X_num_B[:split])
    score_te = -iso.score_samples(X_num_B[split:])
    order = np.argsort(-score_te)
    topk = {f"p@{k}": round(float(yte[order[:k]].mean()), 4) for k in (50, 100, 500)}
    results["M3_unsupervised"] = dict(isoforest_topk=topk, base_rate=round(float(yte.mean()), 4),
                                      auc=float(roc_auc_score(yte, score_te)))
    print("M3:", results["M3_unsupervised"])

    # ---------- M4 联邦对比(按买家分片, FedAvg-LR) ----------
    buyers_tr = [procs[i]["buyer_id"] for i in range(split)]
    shard_map = defaultdict(list)
    for i, b in enumerate(buyers_tr):
        if b:
            shard_map[b].append(i)
    top_buyers = sorted(shard_map, key=lambda b: -len(shard_map[b]))[:8]
    shards = [shard_map[b] for b in top_buyers]
    rest = [i for i in range(split) if buyers_tr[i] not in set(top_buyers)]
    shards.append(rest)
    print(f"M4 shards: {[len(s) for s in shards]}")
    # 标准化: 全局 scaler on train(由集中式使用), 每个 shard 用同一变换避免泄漏
    Xc = np.hstack([X_num_B, np.vstack([sem_tr, sem_te])])
    coef_acc, inter_acc, wsum = None, None, 0.0
    for sh in shards:
        ys = y[sh]
        if len(set(ys)) < 2:
            continue
        m = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
        m.fit(Xc[sh], ys)
        w = len(sh)
        coef_acc = m.coef_.copy() * w if coef_acc is None else coef_acc + m.coef_ * w
        inter_acc = m.intercept_.copy() * w if inter_acc is None else inter_acc + m.intercept_ * w
        wsum += w
    fed = LogisticRegression(C=1.0, max_iter=1)
    fed.coef_ = coef_acc / wsum
    fed.intercept_ = inter_acc / wsum
    fed.classes_ = np.array([0, 1])
    pr_fed = fed.predict_proba(Xc[split:])[:, 1]
    cen = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    cen.fit(Xc[:split], y[:split])
    pr_cen = cen.predict_proba(Xc[split:])[:, 1]
    results["M4_federated"] = dict(
        fedavg_auc=float(roc_auc_score(yte, pr_fed)),
        centralized_auc=float(roc_auc_score(yte, pr_cen)),
        n_shards=len(shards))
    print("M4:", results["M4_federated"])

    (out / "p3_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
