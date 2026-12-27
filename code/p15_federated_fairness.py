# -*- coding: utf-8 -*-
"""Per-shard federation fairness/slice diagnostics (P2 E8).

Uses the same feature construction and splits as p4_federated.py.
Outputs slice metrics for by-buyer and balanced-agency shards, plus
the distribution of local-only model quality across shards.
"""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(r"D:\豆包工作\电子招投标")
BASE = ROOT / "预实验" / "补数" / "全量2025_chilecompra"
OUT = ROOT / "仓库" / "results"
KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]


def open_csv(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def is_cluster(name):
    u = name.upper()
    return any(k in u for k in KEYWORDS)


def canon(name):
    sides = [s.strip() for s in name.split("|") if s.strip()]
    return (sides[-1] if sides else name).upper()


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_avg(shards, Xtr, ytr):
    coefs, ints, ws = [], [], []
    for s in shards:
        ys = ytr[s]
        if len(set(ys.tolist())) < 2:
            continue
        m = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
        m.fit(Xtr[s], ys)
        coefs.append(m.coef_.ravel().copy())
        ints.append(float(m.intercept_[0]))
        ws.append(len(s))
    wsum = float(sum(ws))
    w = sum(c * z for c, z in zip(coefs, ws)) / wsum
    b = sum(z * q for z, q in zip(ints, ws)) / wsum
    return w, b


def metrics(y, p):
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return dict(n=int(len(y)), n_pos=int(np.sum(y)), auc=None, ap=None)
    return dict(n=int(len(y)), n_pos=int(np.sum(y)),
                auc=round(float(roc_auc_score(y, p)), 4),
                ap=round(float(average_precision_score(y, p)), 4))


def main():
    procs = list(csv.DictReader(open_csv(BASE / "processes.csv.gz")))
    bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_csv(BASE / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    n = len(procs)
    split = int(n * 0.7)

    part_hist, win_hist, buyer_hist = defaultdict(int), defaultdict(int), defaultdict(int)
    rows, texts, labels, buyers = [], [], [], []
    pair_hist = defaultdict(int)
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        nb = len(names) or max(int(p["n_bidders"]), 1)
        parts = [part_hist[x] for x in names] or [0]
        wr = [(win_hist[x] / part_hist[x]) if part_hist[x] else 0.0 for x in names]
        max_pair = sum_pair = npair = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                sum_pair += c
                npair += 1
                max_pair = max(max_pair, c)
        n_cluster = sum(1 for x in names if is_cluster(x))
        rows.append(dict(n_bidders=float(nb), mean_part=float(np.mean(parts)) if parts else 0.0,
                         max_part=float(np.max(parts)) if parts else 0.0,
                         mean_winrate=float(np.mean(wr)) if wr else 0.0,
                         max_pair=float(max_pair),
                         mean_pair=float(sum_pair / npair) if npair else 0.0,
                         buyer_procs=float(buyer_hist.get(p["buyer_id"], 0))))
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        labels.append(1 if n_cluster >= 1 else 0)
        buyers.append(p["buyer_id"])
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

    # graph
    node_ids, pair_local = {}, defaultdict(float)
    for p in procs[:split]:
        cn = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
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
        r_idx += [a, b]; c_idx += [b, a]; vals += [w, w]
    A = csr_matrix((vals, (r_idx, c_idx)), shape=(V, V))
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
    G = np.array(gf)

    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xtr_txt = vec.fit_transform(texts[:split]); Xte_txt = vec.transform(texts[split:])
    pos_tr = y[:split] == 1
    centroid = np.asarray(Xtr_txt[pos_tr].mean(axis=0)); centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    sem = np.concatenate([np.asarray(normalize(Xtr_txt) @ centroid.T).ravel(),
                          np.asarray(normalize(Xte_txt) @ centroid.T).ravel()]).reshape(-1, 1)
    num_keys = ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair", "mean_pair", "buyer_procs"]
    X_num = np.array([[r[k] for k in num_keys] for r in rows], dtype=float)
    scaler = StandardScaler(); X_num[:split] = scaler.fit_transform(X_num[:split]); X_num[split:] = scaler.transform(X_num[split:])
    Gs = StandardScaler().fit(G[:split]); G_all = Gs.transform(G)
    Xtr = np.hstack([X_num[:split], G_all[:split], sem[:split]])
    Xte = np.hstack([X_num[split:], G_all[split:], sem[split:]])
    ytr, yte = y[:split], y[split:]
    buyers_tr, buyers_te = buyers[:split], buyers[split:]
    buyers_te = [b if b else None for b in buyers_te]
    del Xtr_txt, Xte_txt, sem, G, G_all, X_num

    out = {}
    # --- by-buyer top8 + rest ---
    shard_map = defaultdict(list)
    for i, b in enumerate(buyers_tr):
        if b:
            shard_map[b].append(i)
    top_buyers = sorted(shard_map, key=lambda b: -len(shard_map[b]))[:8]
    by_shards = [np.array(shard_map[b]) for b in top_buyers]
    rest_idx = np.array([i for i in range(split) if buyers_tr[i] not in set(top_buyers)])
    by_shards.append(rest_idx)
    w, b = fit_avg(by_shards, Xtr, ytr)
    pte = sigmoid(Xte @ w + b)
    by_slices = {}
    for name, s in zip([f"buyer_{i+1}" for i in range(8)] + ["rest"], by_shards):
        if name == "rest":
            te_idx = np.array([j for j, bb in enumerate(buyers_te) if bb not in set(top_buyers)], dtype=int)
        else:
            bid = top_buyers[int(name.split("_")[1]) - 1]
            te_idx = np.array([j for j, bb in enumerate(buyers_te) if bb == bid], dtype=int)
        m = metrics(yte[te_idx], pte[te_idx])
        m["global_model_slice"] = m.copy()
        if len(te_idx):
            # local model fitted on the corresponding training shard, evaluated on same test slice
            ys = ytr[s]
            if len(set(ys.tolist())) >= 2:
                lm = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear").fit(Xtr[s], ys)
                m["local_model_slice"] = metrics(yte[te_idx], lm.predict_proba(Xte[te_idx])[:, 1])
                m["local_model_global"] = metrics(yte, lm.predict_proba(Xte)[:, 1])
            else:
                m["local_model_slice"] = "single-class shard skipped"
        by_slices[name] = m
    out["bybuyer_top8_rest"] = dict(general=metrics(yte, pte), shards=by_slices)

    # --- balanced agency groups on buyer-id rows ---
    ident = np.array([i for i in range(split) if buyers_tr[i]])
    Xid, yid = Xtr[ident], ytr[ident]
    sm = defaultdict(list)
    for k, i in enumerate(ident):
        sm[buyers_tr[i]].append(k)
    load = [0] * 9
    groups = [[] for _ in range(9)]
    buyer_group = {}
    for bname, rs in sorted(sm.items(), key=lambda kv: -len(kv[1])):
        k = int(np.argmin(load))
        groups[k].extend(rs)
        load[k] += len(rs)
        buyer_group[bname] = k
    grp_shards = [np.array(g) for g in groups]
    w2, b2 = fit_avg(grp_shards, Xid, yid)
    pte2 = sigmoid(Xte @ w2 + b2)
    te_ident = np.array([j for j, bb in enumerate(buyers_te) if bb in buyer_group])
    grp_slices = {}
    for k in range(9):
        te_idx = np.array([j for j in te_ident if buyer_group[buyers_te[j]] == k])
        m = metrics(yte[te_idx], pte2[te_idx])
        m["n_train"] = int(len(groups[k])); m["n_agencies"] = int(len(set(buyers_tr[i] for i in ident[groups[k]])))
        m["local_model_global"] = None
        ys = yid[groups[k]]
        if len(set(ys.tolist())) >= 2:
            lm = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear").fit(Xid[groups[k]], ys)
            m["local_model_global"] = metrics(yte, lm.predict_proba(Xte)[:, 1])
            m["local_model_slice"] = metrics(yte[te_idx], lm.predict_proba(Xte[te_idx])[:, 1])
        else:
            m["local_model_slice"] = "single-class shard skipped"
        grp_slices[f"group_{k+1}"] = m
    out["balanced_agency_groups_K9"] = dict(general=metrics(yte, pte2), n_ident_test_rows=int(len(te_ident)),
                                            shards=grp_slices)

    # --- summarize fairness spreads (only slices with AUC) ---
    def summarize(sl):
        aucs = [v.get("global_model_slice", {}).get("auc", v.get("auc")) for v in sl.values()]
        aps = [v.get("global_model_slice", {}).get("ap", v.get("ap")) for v in sl.values()]
        aucs = [x for x in aucs if x is not None]; aps = [x for x in aps if x is not None]
        return dict(n_slices_with_both_classes=len(aucs),
                    min_auc=min(aucs) if aucs else None, median_auc=float(np.median(aucs)) if aucs else None,
                    max_auc=max(aucs) if aucs else None,
                    min_ap=min(aps) if aps else None, median_ap=float(np.median(aps)) if aps else None,
                    max_ap=max(aps) if aps else None)
    out["summary_bybuyer"] = summarize(by_slices)
    out["summary_balanced"] = summarize(grp_slices)
    OUT.mkdir(exist_ok=True)
    (OUT / "p15_federated_fairness.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary_bybuyer": out["summary_bybuyer"], "summary_balanced": out["summary_balanced"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()