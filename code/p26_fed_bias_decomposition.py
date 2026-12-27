# -*- coding: utf-8 -*-
"""Decompose one-shot federated averaging bias into support selection and curvature heterogeneity.

Two partitions on the 2025 Chile training split:
  A. by-buyer K=9 (8 large buyers + rest; one single-class shard skipped);
  B. balanced agency groups K=9 on the 17,518 identified-buyer training rows (all shards used).
For each: compute centralized full fit, selected-support fit, local fits, their averages,
local Hessians, quadratic pooled prediction, and test AUC/AP for each.
"""
import csv
import gzip
import json
import time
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
OUT = ROOT / "跨市场" / "results"
CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]


def open_gz(p):
    return gzip.open(p, "rt", encoding="utf-8", errors="ignore")


def canon(name):
    sides = [s.strip() for s in (name or "").split("|") if s.strip()]
    return (sides[-1] if sides else (name or "")).upper()


def is_cluster(name):
    u = (name or "").upper()
    return any(k in u for k in CLUSTER_KEYWORDS)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_lr(X, y):
    m = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    m.fit(X, y)
    return m.coef_.ravel().copy(), float(m.intercept_[0])


def evalm(X, y, coef, intercept):
    p = sigmoid(X @ coef + intercept)
    return dict(auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)))


def hessian_scalar_and_matrix(X, coef, intercept):
    p = sigmoid(X @ coef + intercept)
    w = p * (1.0 - p)
    H = np.eye(X.shape[1]) + (X.T * w) @ X
    h = float(np.trace(H) / X.shape[1])
    return H, h


def decompose(shards, Xtr, ytr, Xte, yte, label):
    used = [s for s in shards if len(set(ytr[s].tolist())) >= 2]
    skipped = [s for s in shards if len(set(ytr[s].tolist())) < 2]
    rows_used = np.concatenate(used) if used else np.array([], dtype=int)
    rows_skipped = np.concatenate(skipped) if skipped else np.array([], dtype=int)

    c_full, b_full = fit_lr(Xtr, ytr)
    c_sel, b_sel = fit_lr(Xtr[rows_used], ytr[rows_used])

    coefs, inters, hs, ws, Hs = [], [], [], [], []
    for s in used:
        c, b = fit_lr(Xtr[s], ytr[s])
        coefs.append(c); inters.append(b); ws.append(len(s))
        H, h = hessian_scalar_and_matrix(Xtr[s], c, b)
        Hs.append(H); hs.append(h)
    ws = np.asarray(ws, dtype=float); ws = ws / ws.sum()
    coefs = np.asarray(coefs); inters = np.asarray(inters); hs = np.asarray(hs)
    c_avg = (ws[:, None] * coefs).sum(axis=0)
    b_avg = float((ws * inters).sum())

    # quadratic surrogate pooled prediction
    Hbar = sum(w * H for w, H in zip(ws, Hs))
    c_quad = np.linalg.solve(Hbar, sum(w * (H @ c) for w, H, c in zip(ws, Hs, coefs)))
    # scalar-curvature approximation
    hbar = float((ws * hs).sum())
    c_scalar = ((ws * hs)[:, None] * coefs).sum(axis=0) / hbar
    cov_h_theta = (ws[:, None] * (hs - hbar)[:, None] * (coefs - c_avg)).sum(axis=0)
    c_gap_pred = -cov_h_theta / hbar

    obs_gap = c_avg - c_sel
    curvature_gap = c_avg - c_sel
    support_gap = c_sel - c_full
    total_gap = c_avg - c_full
    def norm(v): return float(np.linalg.norm(v))
    def cos(a, b):
        na, nb = norm(a), norm(b)
        return float(np.dot(a, b) / (na * nb)) if na * nb > 0 else None

    out = dict(
        partition=label,
        n_shards=len(shards), n_used=len(used), rows_used=int(len(rows_used)),
        rows_skipped=int(len(rows_skipped)), skipped_share=float(len(rows_skipped) / len(ytr)),
        n_pos_used=int(ytr[rows_used].sum()), n_pos_full=int(ytr.sum()),
        metrics=dict(full=evalm(Xte, yte, c_full, b_full),
                     selected_pool=evalm(Xte, yte, c_sel, b_sel),
                     fedavg=evalm(Xte, yte, c_avg, b_avg)),
        coef_norms=dict(avg_vs_selected=norm(curvature_gap), selected_vs_full=norm(support_gap),
                        avg_vs_full=norm(total_gap), obs_gap_vs_pred=norm(obs_gap - c_gap_pred),
                        obs_gap_vs_quad=norm(obs_gap - (c_avg - c_quad)),
                        coef_full=norm(c_full), coef_selected=norm(c_sel), coef_avg=norm(c_avg),
                        relative_avg_vs_full=norm(total_gap) / max(norm(c_full), 1e-18),
                        relative_support_vs_full=norm(support_gap) / max(norm(c_full), 1e-18)),
        support_projection=dict(
            cos_support_total=cos(support_gap, total_gap),
            projection_coefficient=float(np.dot(support_gap, total_gap) / max(np.dot(total_gap, total_gap), 1e-18)),
            parallel_share_sq=float((np.dot(support_gap, total_gap) / max(np.dot(total_gap, total_gap), 1e-18)) ** 2),
            orthogonal_residual_norm=norm(support_gap - (np.dot(support_gap, total_gap) / max(np.dot(total_gap, total_gap), 1e-18)) * total_gap),
        ),
        support_share_ratio_raw=float(norm(support_gap) ** 2 / max(norm(total_gap) ** 2, 1e-18)),
        curvature_share_ratio_raw=float(norm(curvature_gap) ** 2 / max(norm(total_gap) ** 2, 1e-18)),
        scalar_h=dict(mean=hbar, min=float(hs.min()), max=float(hs.max()),
                      std=float(np.sqrt((ws * (hs - hbar) ** 2).sum()))),
        cos_obs_vs_scalar_pred=cos(obs_gap, c_gap_pred),
        cos_obs_vs_quad_pred=cos(obs_gap, c_avg - c_quad),
        local_h=[round(float(x), 4) for x in hs],
        local_sizes=[int(len(s)) for s in used],
    )
    return out


def main():
    t0 = time.time()
    procs = list(csv.DictReader(open_gz(BASE / "processes.csv.gz")))
    bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_gz(BASE / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    n = len(procs); split = int(n * 0.7)

    part_hist, win_hist, buyer_hist, pair_hist = (defaultdict(int) for _ in range(4))
    rows, texts, labels, buyers = [], [], [], []
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        nb = len(names) or max(int(p["n_bidders"]), 1)
        parts = [part_hist[x] for x in names] or [0]
        wr = [(win_hist[x] / part_hist[x]) if part_hist[x] else 0.0 for x in names]
        mp = sp = npair = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                sp += c; npair += 1; mp = max(mp, c)
        rows.append([float(nb), float(np.mean(parts)), float(np.max(parts)), float(np.mean(wr)),
                     float(mp), float(sp / npair) if npair else 0.0, float(buyer_hist.get(p["buyer_id"], 0))])
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        labels.append(1 if any(is_cluster(x) for x in names) else 0)
        buyers.append(p["buyer_id"])
        ws = winner_by_proc.get(p["ocid"], set())
        for x in names:
            part_hist[x] += 1
            if x in ws: win_hist[x] += 1
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair_hist[tuple(sorted((names[i], names[j])))] += 1
        if p["buyer_id"]:
            buyer_hist[p["buyer_id"]] += 1
    y = np.asarray(labels)

    # graph features (same as p4)
    node_ids, pair_local = {}, defaultdict(float)
    for p in procs[:split]:
        cn = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
        for i in range(len(cn)):
            node_ids.setdefault(cn[i], len(node_ids))
            for j in range(i + 1, len(cn)):
                node_ids.setdefault(cn[j], len(node_ids))
                pair_local[tuple(sorted((node_ids[cn[i]], node_ids[cn[j]])))] += 1.0
    V = len(node_ids)
    r_idx, c_idx, vals = [], [], []
    for (a, b), w in pair_local.items():
        r_idx += [a, b]; c_idx += [b, a]; vals += [w, w]
    A = csr_matrix((vals, (r_idx, c_idx)), shape=(V, V))
    U, s, _ = svds(A.astype(float), k=32, v0=np.random.default_rng(0).standard_normal(V))
    emb = normalize(U * np.sqrt(s))
    G = []
    for p in procs:
        idxs = [node_ids[canon(x)] for x in bids_by_proc.get(p["ocid"], []) if canon(x) in node_ids]
        if idxs:
            E = emb[idxs]
            G.append([float(np.linalg.norm(E.mean(axis=0))), float(E.max(axis=0).mean()),
                      float(np.mean([np.dot(E[i], E[j]) for i in range(len(idxs)) for j in range(i + 1, len(idxs))])) if len(idxs) > 1 else 0.0])
        else:
            G.append([0.0, 0.0, 0.0])
    G = np.asarray(G)

    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Ttr = vec.fit_transform(texts[:split]); Tte = vec.transform(texts[split:])
    cen = np.asarray(Ttr[y[:split] == 1].mean(axis=0)); cen = cen / (np.linalg.norm(cen) + 1e-9)
    sem = np.concatenate([np.asarray(normalize(Ttr) @ cen.T).ravel(),
                          np.asarray(normalize(Tte) @ cen.T).ravel()]).reshape(-1, 1)

    X_num = np.asarray(rows, dtype=float)
    sc = StandardScaler(); X_num[:split] = sc.fit_transform(X_num[:split]); X_num[split:] = sc.transform(X_num[split:])
    Gs = StandardScaler().fit(G[:split]); G = Gs.transform(G)
    X = np.hstack([X_num, G, sem])
    Xtr, Xte = X[:split], X[split:]; ytr, yte = y[:split], y[split:]
    buyers_tr = buyers[:split]

    # A. by-buyer K=9: 8 largest buyers + rest
    sm = defaultdict(list)
    for i, b in enumerate(buyers_tr):
        if b: sm[b].append(i)
    top = sorted(sm, key=lambda b: -len(sm[b]))[:8]
    sh = [np.asarray(sm[b], dtype=int) for b in top]
    sh.append(np.asarray([i for i in range(split) if buyers_tr[i] not in set(top)], dtype=int))
    resA = decompose(sh, Xtr, ytr, Xte, yte, "by_buyer_K9")

    # B. balanced agency groups K=9 on identified-buyer rows
    ident = np.asarray([i for i in range(split) if buyers_tr[i]], dtype=int)
    Xid, yid = Xtr[ident], ytr[ident]
    smid = defaultdict(list)
    for k, i in enumerate(ident):
        smid[buyers_tr[i]].append(k)
    groups = [[] for _ in range(9)]; load = [0] * 9
    for b, rows_b in sorted(smid.items(), key=lambda kv: -len(kv[1])):
        k = int(np.argmin(load)); groups[k].extend(rows_b); load[k] += len(rows_b)
    shb = [np.asarray(g, dtype=int) for g in groups]
    resB = decompose(shb, Xid, yid, Xte, yte, "balanced_agency_K9_identified")

    res = dict(protocol=dict(n_train=int(split), n_test=int(len(yte)), features=int(X.shape[1])),
               by_buyer_K9=resA, balanced_agency_K9=resB, runtime_sec=round(time.time() - t0, 1))
    (OUT / "p26_fed_bias_decomposition.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k in ["by_buyer_K9", "balanced_agency_K9"]}, indent=2)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())