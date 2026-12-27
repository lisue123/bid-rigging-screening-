# -*- coding: utf-8 -*-
"""Degree-residual topology test on the 2025 Chile main split.

Question: does topology beyond node degree add screening signal over the
degree-only baseline (AP 0.955)?  We compare:
  - raw adjacency spectral embedding (primary)
  - degree-only baseline
  - PPMI residual embedding: max(log(W_ij * sum(d)/(d_i d_j)), 0)
  - signed configuration-model residual: W - d d^T / sum(d)
and test whether adding PPMI/residual features to the degree baseline improves AP.
"""
import csv
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(r"D:\豆包工作\电子招投标")
BASE = ROOT / "预实验" / "补数" / "全量2025_chilecompra"
OUT = ROOT / "跨市场" / "results"
SEEDS = [42, 1, 7, 13, 2026]
CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]


def open_gz(p):
    return gzip.open(p, "rt", encoding="utf-8", errors="ignore")


def canon(name):
    sides = [s.strip() for s in (name or "").split("|") if s.strip()]
    return (sides[-1] if sides else (name or "")).upper()


def fit_gbt_ens(Xtr, ytr, Xte, seeds=SEEDS):
    preds = []
    for sd in seeds:
        m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
        m.fit(Xtr, ytr)
        preds.append(m.predict_proba(Xte)[:, 1])
    return np.mean(preds, axis=0)


def metrics(y, s):
    y = np.asarray(y); s = np.asarray(s)
    o = np.argsort(-s, kind="mergesort")
    out = dict(n=int(len(y)), n_pos=int(y.sum()), prevalence=float(y.mean()),
               auc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)))
    for k in (50, 100, 500):
        kk = min(k, len(y))
        out[f"p@{k}"] = float(y[o[:kk]].mean())
    return out


def paired_boot(y, a, b, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    dap, dauc = [], []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(y[idx]):
            dap.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
            dauc.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    def summarize(obs, d):
        d = np.asarray(d)
        return dict(point=float(obs), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    p_one_sided=float((d <= 0).mean()), p_two_sided=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    return dict(delta_ap=summarize(average_precision_score(y, a) - average_precision_score(y, b), dap),
                delta_auc=summarize(roc_auc_score(y, a) - roc_auc_score(y, b), dauc), B=B, seed=seed)


def cluster_boot(y, a, b, clusters, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos_groups = sorted(set(c for c, yy in zip(clusters, y) if yy == 1 and c))
    idx_by = {g: np.where((y == 1) & (np.asarray(clusters) == g))[0] for g in pos_groups}
    neg_idx = np.where(y == 0)[0]
    dap, dauc = [], []
    for _ in range(B):
        chosen = rng.choice(pos_groups, size=len(pos_groups), replace=True)
        pos_sel = np.concatenate([idx_by[g] for g in chosen])
        neg_sel = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([pos_sel, neg_sel]); yy = y[idx]
        if 0 < yy.sum() < len(yy):
            dap.append(average_precision_score(yy, a[idx]) - average_precision_score(yy, b[idx]))
            dauc.append(roc_auc_score(yy, a[idx]) - roc_auc_score(yy, b[idx]))
    def summ(obs, d):
        d = np.asarray(d)
        return dict(point=float(obs), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    p_two_sided=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    return dict(delta_ap=summ(average_precision_score(y, a) - average_precision_score(y, b), dap),
                delta_auc=summ(roc_auc_score(y, a) - roc_auc_score(y, b), dauc), B=B, seed=seed,
                pos_groups=pos_groups)

def metric_ci(y, s, B=1000, seed=0):
    """Percentile bootstrap CI for absolute AUC, AP and p@500 (tender-level)."""
    y = np.asarray(y); s = np.asarray(s)
    rng = np.random.default_rng(seed)
    auc, ap, p500 = [], [], []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        yy = y[idx]; ss = s[idx]
        if 0 < yy.sum() < len(yy):
            auc.append(roc_auc_score(yy, ss))
            ap.append(average_precision_score(yy, ss))
            o = np.argsort(-ss, kind="mergesort")
            p500.append(float(yy[o[:min(500, len(yy))]].mean()))
    out = {"auc": [], "ap": [], "p@500": []}
    for k, vals in (("auc", auc), ("ap", ap), ("p@500", p500)):
        vals = np.asarray(vals)
        out[k] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    return out


def cluster_metric_ci(y, s, clusters, B=1000, seed=0):
    """Cluster bootstrap CI for absolute metrics with five positive-cluster groups."""
    y = np.asarray(y); s = np.asarray(s); clusters = np.asarray(clusters)
    pos_groups = sorted(set(c for c, yy in zip(clusters, y) if yy == 1 and c))
    idx_by = {g: np.where((y == 1) & (clusters == g))[0] for g in pos_groups}
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    auc, ap, p500 = [], [], []
    for _ in range(B):
        chosen = rng.choice(pos_groups, size=len(pos_groups), replace=True)
        pos_sel = np.concatenate([idx_by[g] for g in chosen])
        neg_sel = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([pos_sel, neg_sel])
        yy = y[idx]; ss = s[idx]
        if 0 < yy.sum() < len(yy):
            auc.append(roc_auc_score(yy, ss))
            ap.append(average_precision_score(yy, ss))
            o = np.argsort(-ss, kind="mergesort")
            p500.append(float(yy[o[:min(500, len(yy))]].mean()))
    out = {}
    for k, vals in (("auc", auc), ("ap", ap), ("p@500", p500)):
        vals = np.asarray(vals)
        out[k] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    return out


def build_suite(procs, bids_by_proc, split, dim=32):
    node_ids = {}
    pair_local = defaultdict(float)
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
    ri, ci, vv = [], [], []
    for (a, b), w in pair_local.items():
        ri += [a, b]; ci += [b, a]; vv += [w, w]
    W = csr_matrix((vv, (ri, ci)), shape=(V, V), dtype=float)
    W.setdiag(0); W.eliminate_zeros()
    d = np.asarray(W.sum(axis=1)).ravel()
    sum_d = float(d.sum())

    # PPMI: positive pointwise mutual information relative to configuration-model expectation
    Wc = W.tocoo()
    pmi_vals = np.log((Wc.data * sum_d) / (d[Wc.row] * d[Wc.col] + 1e-12))
    pmi = csr_matrix((np.maximum(pmi_vals, 0.0), (Wc.row, Wc.col)), shape=(V, V))
    pmi.setdiag(0); pmi.eliminate_zeros()

    # signed residual operator R x = W x - d (d^T x) / sum_d
    def mv(x):
        return W.dot(x) - d * (np.dot(d, x) / sum_d)

    Rop = LinearOperator((V, V), matvec=mv, rmatvec=mv, dtype=float)

    def emb_of(M, use_operator=False):
        v0 = np.random.default_rng(0).standard_normal(V)
        U, s, _ = svds(M, k=dim, v0=v0)
        return normalize(U * np.sqrt(np.maximum(s, 0.0)))

    E_raw = emb_of(W)
    E_ppmi = emb_of(pmi)
    E_res = emb_of(Rop, use_operator=True)

    def aggs(E):
        feats = []
        for p in procs:
            names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
            idxs = [node_ids[x] for x in names if x in node_ids]
            if not idxs:
                feats.append([0.0, 0.0, 0.0]); continue
            EE = E[idxs]
            nm = float(np.linalg.norm(EE.mean(axis=0)))
            mx = float(EE.max(axis=0).mean())
            if len(idxs) > 1:
                cos = float(np.mean([np.dot(EE[i], EE[j]) for i in range(len(idxs))
                                     for j in range(i + 1, len(idxs))]))
            else:
                cos = 0.0
            feats.append([nm, mx, cos])
        return np.asarray(feats)

    degf = []
    for p in procs:
        names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
        dd = [d[node_ids[x]] for x in names if x in node_ids]
        if dd:
            l = np.log1p(np.asarray(dd))
            pair = float(np.mean([l[i] * l[j] for i in range(len(l)) for j in range(i + 1, len(l))])) if len(l) > 1 else 0.0
            degf.append([float(l.mean()), float(l.max()), pair])
        else:
            degf.append([0.0, 0.0, 0.0])
    return dict(raw=aggs(E_raw), ppmi=aggs(E_ppmi), residual=aggs(E_res),
                degree=np.asarray(degf), V=V, edges=len(pair_local))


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
    rows, texts, labels, clusters = [], [], [], []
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
        hit = set()
        for x in names:
            u = (x or "").upper()
            for k in CLUSTER_KEYWORDS:
                if k in u: hit.add(k)
        labels.append(1 if hit else 0)
        clusters.append("|".join(sorted(hit)))
        ws = winner_by_proc.get(p["ocid"], set())
        for x in names:
            part_hist[x] += 1
            if x in ws: win_hist[x] += 1
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair_hist[tuple(sorted((names[i], names[j])))] += 1
        if p["buyer_id"]:
            buyer_hist[p["buyer_id"]] += 1

    y = np.asarray(labels); ytr, yte = y[:split], y[split:]
    X = np.asarray(rows, dtype=float)
    sc = StandardScaler(); X[:split] = sc.fit_transform(X[:split]); X[split:] = sc.transform(X[split:])

    # Semantic anchor (same as main pipeline)
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Ttr = vec.fit_transform(texts[:split]); Tte = vec.transform(texts[split:])
    cen = np.asarray(Ttr[ytr == 1].mean(axis=0)); cen = cen / (np.linalg.norm(cen) + 1e-9)
    sem = np.concatenate([np.asarray(normalize(Ttr) @ cen.T).ravel(),
                          np.asarray(normalize(Tte) @ cen.T).ravel()])
    sem = sem.reshape(-1, 1)

    S = build_suite(procs, bids_by_proc, split)
    feats = {}
    for tag in ("raw", "ppmi", "residual", "degree"):
        f = S[tag]
        ss = StandardScaler().fit(f[:split])
        feats[tag] = ss.transform(f)

    configs = {
        "struct": (X[:split], X[split:]),
        "struct_raw": (np.hstack([X[:split], feats["raw"][:split]]), np.hstack([X[split:], feats["raw"][split:]])),
        "struct_degree": (np.hstack([X[:split], feats["degree"][:split]]), np.hstack([X[split:], feats["degree"][split:]])),
        "struct_ppmi": (np.hstack([X[:split], feats["ppmi"][:split]]), np.hstack([X[split:], feats["ppmi"][split:]])),
        "struct_residual": (np.hstack([X[:split], feats["residual"][:split]]), np.hstack([X[split:], feats["residual"][split:]])),
        "struct_degree_ppmi": (np.hstack([X[:split], feats["degree"][:split], feats["ppmi"][:split]]),
                               np.hstack([X[split:], feats["degree"][split:], feats["ppmi"][split:]])),
        "struct_degree_residual": (np.hstack([X[:split], feats["degree"][:split], feats["residual"][:split]]),
                                   np.hstack([X[split:], feats["degree"][split:], feats["residual"][split:]])),
    }
    scores, res = {}, dict(protocol=dict(n=int(n), split=int(split), graph_nodes=int(S["V"]),
                                          graph_edges=int(S["edges"]), splits=True), models={}, comparisons={})
    for tag, (A, B) in configs.items():
        pred = fit_gbt_ens(A, ytr, B)
        scores[tag] = pred
        res["models"][tag] = metrics(yte, pred)
        print(tag, round(res["models"][tag]["auc"], 4), round(res["models"][tag]["ap"], 4), flush=True)

    for name, (a, b) in {
        "ppmi_vs_degree": ("struct_ppmi", "struct_degree"),
        "residual_vs_degree": ("struct_residual", "struct_degree"),
        "degree_ppmi_vs_degree": ("struct_degree_ppmi", "struct_degree"),
        "degree_residual_vs_degree": ("struct_degree_residual", "struct_degree"),
        "raw_vs_degree": ("struct_raw", "struct_degree"),
        "degree_residual_vs_raw": ("struct_degree_residual", "struct_raw"),
    }.items():
        res["comparisons"][name] = paired_boot(yte, scores[a], scores[b], B=1000, seed=0)
    res["cluster_comparisons"] = {}
    for name, (a, b) in {
        "ppmi_vs_degree": ("struct_ppmi", "struct_degree"),
        "residual_vs_degree": ("struct_residual", "struct_degree"),
        "degree_ppmi_vs_degree": ("struct_degree_ppmi", "struct_degree"),
        "degree_residual_vs_degree": ("struct_degree_residual", "struct_degree"),
        "raw_vs_degree": ("struct_raw", "struct_degree"),
        "degree_residual_vs_raw": ("struct_degree_residual", "struct_raw"),
    }.items():
        res["cluster_comparisons"][name] = cluster_boot(yte, scores[a], scores[b], clusters[split:], B=1000, seed=0)

    res["absolute_metric_cis"] = {}
    for tag in ("struct_raw", "struct_degree", "struct_degree_residual"):
        res["absolute_metric_cis"][tag] = {
            "tender": metric_ci(yte, scores[tag], B=1000, seed=0),
            "cluster": cluster_metric_ci(yte, scores[tag], clusters[split:], B=1000, seed=0),
        }

    with open(OUT / "p23_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["y", "clusters"] + sorted(scores))
        for i in range(len(yte)):
            w.writerow([int(yte[i]), clusters[split + i]] + [f"{scores[t][i]:.8g}" for t in sorted(scores)])

    res["runtime_sec"] = round(time.time() - t0, 1)
    (OUT / "p23_degree_residual.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res["comparisons"], indent=2)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())