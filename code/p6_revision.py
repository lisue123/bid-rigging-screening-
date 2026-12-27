# -*- coding: utf-8 -*-
"""P6 修订实验 (审稿响应)
  E1 留一集群泛化 (leave-one-cluster-out): 训练段剔除集群X的全部招标,
     在完整测试段上评估整体 AUC/AP 与集群X招标的检出排名。
  E2 新颖度分层 (novelty stratification): 按测试段正样本与训练段的
     历史共现暴露度分层, 检验检出是否仅依赖先验共现记录。
  E3 IsolationForest contamination 敏感性 (结构 / 结构+图 两组特征)。
  E4 类别消融: 无监督 TruncatedSVD 类别特征 vs 监督语义质心。
  E5 bootstrap 显著性: AP 增益的配对检验。
  E6 测试段按月稳健性 (历史可得性漂移)。
  E7 by-buyer 分片尺寸 (修正文稿 min-shard 口径)。
特征/切分与 P3/P4 完全一致: Setting B 7维结构 + 图3维 + 语义1维, 时间70/30。
用法: python p6_revision.py <补数目录> --outdir <输出>
"""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds, svds as _svds
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]


def open_csv(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def canon(name):
    sides = [s.strip() for s in name.split("|") if s.strip()]
    return (sides[-1] if sides else name).upper()


def build_graph(procs, bids_by_proc, train_idx):
    """训练子集上的同现网络谱嵌入 (d=32, 固定v0) + 项目级3维特征(全量)。"""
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
        r += [a, b]; c += [b, a]; v += [w, w]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--prefix", default="全量2025_chilecompra")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    R = {}

    # ---------- 加载 (与 P3 同款) ----------
    procs = list(csv.DictReader(open_csv(base / args.prefix / "processes.csv.gz")))
    bids_by_proc = defaultdict(list)
    winner_by_proc = defaultdict(set)
    for r in csv.DictReader(open_csv(base / args.prefix / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    n = len(procs); split = int(n * 0.7)

    part_hist, win_hist, buyer_hist, pair_hist = (defaultdict(int) for _ in range(4))
    rows, texts, labels, months, expo_list = [], [], [], [], []
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        nb = len(names) or max(int(p["n_bidders"]), 1)
        # E2 先验共现暴露度: 仅用严格早于当前招标的历史 (同一名字口径, 不做大写归一)
        expo_max = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                if c > expo_max:
                    expo_max = c
        expo_list.append(expo_max)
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
        months.append((p["tender_period_end"] or "")[:7])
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
    yte = y[split:]
    texts = np.array(texts)
    print(f"loaded n={n} pos={int(y.sum())} test_pos={int(yte.sum())}")

    num_keys = ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair",
                "mean_pair", "buyer_procs"]
    X_num = np.array([[r[k] for k in num_keys] for r in rows], dtype=float)
    sc = StandardScaler(); X_num[:split] = sc.fit_transform(X_num[:split])
    X_num[split:] = sc.transform(X_num[split:])

    # 训练段先验共现暴露度 (用于 E2 新颖度分层): 在单遍循环中, 严格先于当前招标的历史
    prior_pair_exposure = expo_list
    assert len(prior_pair_exposure) == n

    # ---------- 基准特征 (同 P3 Setting B: 结构+图+语义, GBT fixed-v0) ----------
    G = build_graph(procs, bids_by_proc, range(split))
    Gs = StandardScaler().fit(G[:split]); G_all = Gs.transform(G)

    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xtr_txt = vec.fit_transform(texts[:split]); Xte_txt = vec.transform(texts[split:])
    pos_tr = y[:split] == 1
    cn = np.asarray(Xtr_txt[pos_tr].mean(axis=0)); cn = cn / (np.linalg.norm(cn) + 1e-9)
    sem = np.concatenate([np.asarray(normalize(Xtr_txt) @ cn.T).ravel(),
                          np.asarray(normalize(Xte_txt) @ cn.T).ravel()]).reshape(-1, 1)

    Xtr0 = np.hstack([X_num[:split], G_all[:split], sem[:split]])
    Xte0 = np.hstack([X_num[split:], G_all[split:], sem[split:]])
    ytr = y[:split]

    def fit_gbdt(Xa, ya, sd):
        m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
        m.fit(Xa, ya); return m

    m0 = fit_gbdt(Xtr0, ytr, args.seed)
    pr0 = m0.predict_proba(Xte0)[:, 1]
    base_auc = float(roc_auc_score(yte, pr0)); base_ap = float(average_precision_score(yte, pr0))
    R["baseline"] = dict(auc=round(base_auc, 4), ap=round(base_ap, 4))
    print("baseline:", R["baseline"])

    # ---------- E1 留一集群泛化 ----------
    firm_in_proc = {k: np.array([1 if any(k in x.upper() for x in bids_by_proc.get(p["ocid"], []))
                                 else 0 for p in procs]) for k in CLUSTER_KEYWORDS}
    E1 = {}
    for firm in CLUSTER_KEYWORDS:
        mask_tr = firm_in_proc[firm][:split].astype(bool)
        keep = np.where(~mask_tr)[0]           # 训练段剔除集群X
        Gx = build_graph(procs, bids_by_proc, keep)   # 共现网络不含X
        Gsx = StandardScaler().fit(Gx[keep]); Gall_x = Gsx.transform(Gx)
        v2 = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
        T_tr = v2.fit_transform(texts[keep])
        pos_keep = y[keep] == 1
        c2 = np.asarray(T_tr[pos_keep].mean(axis=0)); c2 = c2 / (np.linalg.norm(c2) + 1e-9)
        sem_keep = np.asarray(normalize(T_tr) @ c2.T).ravel().reshape(-1, 1)
        sem_te_x = np.asarray(normalize(v2.transform(texts[split:])) @ c2.T).ravel().reshape(-1, 1)
        Xtr_x = np.hstack([X_num[keep], Gall_x[keep], sem_keep])
        Xte_x = np.hstack([X_num[split:], Gall_x[split:], sem_te_x])
        mx = fit_gbdt(Xtr_x, y[keep], args.seed)
        prx = mx.predict_proba(Xte_x)[:, 1]
        te_mask = firm_in_proc[firm][split:].astype(bool)
        nte = int(te_mask.sum())
        auc_x = float(roc_auc_score(yte, prx)); ap_x = float(average_precision_score(yte, prx))
        order = np.argsort(-prx)
        hit500 = float(np.mean(np.isin(np.where(te_mask)[0], order[:500])))
        # 集群X样本的分数分位 (相对全测试段)
        pct = float(np.mean([np.mean(prx <= s) for s in prx[te_mask]]))
        E1[firm] = dict(n_test_tenders=nte, auc_full=round(auc_x, 4), ap_full=round(ap_x, 4),
                        hit_at_500=round(hit500, 4) if nte else None,
                        mean_score_percentile=round(pct, 4) if nte else None)
        print(f"E1 {firm}: {E1[firm]}")
    R["E1_leave_one_cluster_out"] = E1

    # ---------- E2 新颖度分层 ----------
    expo = np.array(prior_pair_exposure)
    nov = expo[split:] == 0
    fam = ~nov
    n_nov_pos = int((yte == 1)[nov].sum())
    R["E2_novelty"] = dict(
        definition="max historical pair co-occurrence count over strictly earlier tenders; 0 = novel",
        n_test=int(len(yte)), n_test_novel=int(nov.sum()), n_test_familiar=int(fam.sum()),
        n_test_pos=int(yte.sum()),
        n_novel=n_nov_pos, n_familiar=int((yte == 1)[fam].sum()),
        n_train_novel=int((expo[:split] == 0).sum()),
        auc_novel=float(roc_auc_score(yte[nov], pr0[nov])) if n_nov_pos > 0 and
            len(set(yte[nov])) > 1 else None,
        auc_familiar=float(roc_auc_score(yte[fam], pr0[fam])) if (yte[fam]).sum() > 0 and
            len(set(yte[fam])) > 1 else None,
        ap_novel=float(average_precision_score(yte[nov], pr0[nov])) if n_nov_pos > 0 else None,
        ap_familiar=float(average_precision_score(yte[fam], pr0[fam])) if (yte[fam]).sum() > 0 and
            (yte[fam]).sum() < len(yte[fam]) else None,
        hit500_novel=float(np.isin(np.where(nov & (yte == 1))[0], np.argsort(-pr0)[:500]).mean())
            if n_nov_pos > 0 else None,
        hit500_familiar=float(np.isin(np.where(fam & (yte == 1))[0], np.argsort(-pr0)[:500]).mean())
            if (fam & (yte == 1)).any() else None)
    print("E2:", R["E2_novelty"])

    # ---------- E3 contamination 敏感性 ----------
    E3 = {}
    for tag, Xf in (("struct", X_num), ("struct_graph",
                    np.hstack([X_num, G_all]))):
        for cont in (0.005, 0.01, 0.02, float(y.mean()), 0.08, 0.15, 0.30):
            iso = IsolationForest(n_estimators=300, random_state=42, contamination=cont)
            iso.fit(Xf[:split])
            s = -iso.score_samples(Xf[split:])
            o = np.argsort(-s)
            E3[f"{tag}_c{cont:.4f}"] = dict(
                auc=round(float(roc_auc_score(yte, s)), 4),
                p50=round(float(yte[o[:50]].mean()), 4),
                p100=round(float(yte[o[:100]].mean()), 4),
                p500=round(float(yte[o[:500]].mean()), 4))
    R["E3_contamination"] = E3
    print("E3 done")

    # ---------- E4 类别消融 (无监督 SVD 类别特征 vs 监督语义质心) ----------
    svd_cat = TruncatedSVD(n_components=10, random_state=42)
    cat_tr = svd_cat.fit_transform(Xtr_txt); cat_te = svd_cat.transform(Xte_txt)
    def lr_eval(Xa, Xb, sd=args.seed):
        m = LogisticRegression(C=1.0, max_iter=2000, random_state=sd, solver="liblinear")
        m.fit(Xa, ytr); p = m.predict_proba(Xb)[:, 1]
        return dict(auc=round(float(roc_auc_score(yte, p)), 4),
                    ap=round(float(average_precision_score(yte, p)), 4))
    E4 = dict(
        struct=lr_eval(X_num[:split], X_num[split:]),
        struct_sem=lr_eval(np.hstack([X_num[:split], sem[:split]]),
                           np.hstack([X_num[split:], sem[split:]])),
        struct_cat=lr_eval(np.hstack([X_num[:split], cat_tr]),
                           np.hstack([X_num[split:], cat_te])),
        struct_cat_sem=lr_eval(np.hstack([X_num[:split], cat_tr, sem[:split]]),
                               np.hstack([X_num[split:], cat_te, sem[split:]])))
    R["E4_category_ablation"] = E4
    print("E4 (LR):", E4)
    # 同四组特征的 5 种子 GBT 集成, 供 Table 中 "five-seed GBT ablation" 行使用
    seeds_e4 = [42, 1, 7, 13, 2026]
    def gbt_eval(Xa, Xb):
        p = np.zeros(len(yte))
        for sd in seeds_e4:
            m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
            m.fit(Xa, ytr)
            p += m.predict_proba(Xb)[:, 1]
        p /= len(seeds_e4)
        return dict(auc=round(float(roc_auc_score(yte, p)), 4),
                    ap=round(float(average_precision_score(yte, p)), 4))
    E4g = dict(
        struct=gbt_eval(X_num[:split], X_num[split:]),
        struct_sem=gbt_eval(np.hstack([X_num[:split], sem[:split]]),
                            np.hstack([X_num[split:], sem[split:]])),
        struct_cat=gbt_eval(np.hstack([X_num[:split], cat_tr]),
                            np.hstack([X_num[split:], cat_te])),
        struct_cat_sem=gbt_eval(np.hstack([X_num[:split], cat_tr, sem[:split]]),
                                np.hstack([X_num[split:], cat_te, sem[split:]])))
    R["E4_category_ablation_gbt_5seed"] = E4g
    print("E4 (GBT 5-seed):", E4g)

    # ---------- E5 bootstrap 显著性 (5-seed ensemble 配对比较) ----------
    seeds = [42, 1, 7, 13, 2026]
    def seed_ensemble(make_X_tr, make_X_te):
        p = np.zeros(len(yte))
        for sd in seeds:
            m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
            m.fit(make_X_tr, ytr)
            p += m.predict_proba(make_X_te)[:, 1]
        return p / len(seeds)
    p_struct = seed_ensemble(X_num[:split], X_num[split:])
    p_graph = seed_ensemble(np.hstack([X_num[:split], G_all[:split]]),
                            np.hstack([X_num[split:], G_all[split:]]))
    p_full_ens = seed_ensemble(Xtr0, Xte0)
    B = 1000
    rng = np.random.default_rng(0)

    def boot(a, b):
        d = []
        for _ in range(B):
            idx = rng.integers(0, len(yte), len(yte))
            d.append(average_precision_score(yte[idx], a[idx])
                     - average_precision_score(yte[idx], b[idx]))
        d = np.array(d)
        return dict(point=round(float(average_precision_score(yte, a)
                                        - average_precision_score(yte, b)), 4),
                    ci95=[round(float(np.percentile(d, 2.5)), 4),
                          round(float(np.percentile(d, 97.5)), 4)],
                    p_one_sided=round(float((d <= 0).mean()), 4))
    R["E5_bootstrap_ap_gain"] = dict(
        struct_vs_struct_graph=boot(p_graph, p_struct),
        struct_vs_struct_graph_sem=boot(p_full_ens, p_struct),
        struct_graph_vs_struct_graph_sem=boot(p_full_ens, p_graph),
        ensemble_ap=dict(struct=round(float(average_precision_score(yte, p_struct)), 4),
                         struct_graph=round(float(average_precision_score(yte, p_graph)), 4),
                         struct_graph_sem=round(float(average_precision_score(yte, p_full_ens)), 4)),
        ensemble_auc=dict(struct=round(float(roc_auc_score(yte, p_struct)), 4),
                          struct_graph=round(float(roc_auc_score(yte, p_graph)), 4),
                          struct_graph_sem=round(float(roc_auc_score(yte, p_full_ens)), 4)),
        single_seed42=dict(auc=round(base_auc, 4), ap=round(base_ap, 4)),
        n_boot=B, seeds=seeds,
        note="all comparisons use 5-seed probability ensembles of the same GBT configuration")
    print("E5:", R["E5_bootstrap_ap_gain"])

    # ---------- E6 测试段按月稳健性 ----------
    E6 = {}
    for mth in sorted(set(months[split:])):
        sel = np.array([months[i] == mth for i in range(split, n)])
        if sel.sum() < 100 or len(set(yte[sel])) < 2:
            continue
        E6[mth] = dict(n=int(sel.sum()), pos=int(yte[sel].sum()),
                       auc=round(float(roc_auc_score(yte[sel], pr0[sel])), 4),
                       ap=round(float(average_precision_score(yte[sel], pr0[sel])), 4))
    R["E6_test_by_month"] = E6
    print("E6:", E6)

    # ---------- E7 by-buyer 分片尺寸 ----------
    from collections import Counter
    buyers = [procs[i]["buyer_id"] for i in range(split)]
    cnt = Counter(b for b in buyers if b)
    top8 = [b for b, _ in cnt.most_common(8)]
    sizes = [cnt[b] for b in top8] + [split - sum(cnt[b] for b in top8)]
    R["E7_bybuyer_shard_sizes"] = dict(sizes=[int(s) for s in sizes],
                                       min_shard=int(min(sizes)))
    print("E7:", R["E7_bybuyer_shard_sizes"])

    (out / "p6_revision_results.json").write_text(
        json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", out / "p6_revision_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
