# -*- coding: utf-8 -*-
"""P12 multi-year leave-one-cluster-out (LOCO) on 2022-2024 ChileCompra panels.

Replicates the 2025 LOCO protocol in each calendar year: 70/30 chronological
split, exclude every training tender that mentions the held-out cluster, rebuild
graph and TF-IDF centroid on the remaining training rows, train GBDT, then score
the full test segment. Reports overall AUC/AP and held-out-firm hit@500.
"""
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(r"D:\豆包工作\电子招投标\预实验\跨年补数")
PANEL = ROOT / "panel"
OUT = Path(r"D:\豆包工作\电子招投标\仓库\results")
OUT.mkdir(exist_ok=True)
KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
NUM_KEYS = ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair", "mean_pair", "buyer_procs"]
SEEDS = [42, 1]


def open_gz(p):
    return gzip.open(p, "rt", encoding="utf-8", errors="ignore")


def canon(name):
    sides = [s.strip() for s in name.split("|") if s.strip()]
    return (sides[-1] if sides else name).upper()


def load_year(year):
    procs = list(csv.DictReader(open_gz(PANEL / f"processes_{year}.csv.gz")))
    bids_by_proc, winners = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_gz(PANEL / f"bids_{year}.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] in ("1", 1):
            winners[r["ocid"]].add(r["tenderer_name"])
    procs = list({r["ocid"]: r for r in procs}.values())
    procs.sort(key=lambda x: (x["tender_period_end"] or "", x["ocid"]))
    return procs, bids_by_proc, winners


def build_features(procs, bids_by_proc, winners):
    part_hist, win_hist, buyer_hist, pair_hist = (defaultdict(int) for _ in range(4))
    rows, texts, labels, clusters = [], [], [], []
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        nb = len(names) or max(int(float(p["n_bidders"] or 1)), 1)
        parts = [part_hist[x] for x in names] or [0]
        wr = [(win_hist[x] / part_hist[x]) if part_hist[x] else 0.0 for x in names]
        max_pair = sum_pair = npair = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                sum_pair += c; npair += 1; max_pair = max(max_pair, c)
        rows.append(dict(n_bidders=float(nb), mean_part=float(np.mean(parts)) if parts else 0.0,
                         max_part=float(np.max(parts)) if parts else 0.0,
                         mean_winrate=float(np.mean(wr)) if wr else 0.0,
                         max_pair=float(max_pair), mean_pair=float(sum_pair / npair) if npair else 0.0,
                         buyer_procs=float(buyer_hist.get(p["buyer_id"], 0))))
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        hit = sorted({k for x in names if x for k in KEYWORDS if k in x.upper()})
        labels.append(1 if hit else 0)
        clusters.append("|".join(hit))
        wset = winners.get(p["ocid"], set())
        for x in names:
            part_hist[x] += 1
            if x in wset:
                win_hist[x] += 1
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair_hist[tuple(sorted((names[i], names[j])))] += 1
        if p["buyer_id"]:
            buyer_hist[p["buyer_id"]] += 1
    X = np.asarray([[r[k] for k in NUM_KEYS] for r in rows], dtype=float)
    return X, texts, np.asarray(labels), clusters


def build_graph(procs, bids_by_proc, keep):
    node_ids = {}
    pair_local = defaultdict(float)
    for i in keep:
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
    A = csr_matrix((v, (r, c)), shape=(V, V), dtype=float)
    if V > 33:
        U, s, _ = svds(A, k=32, v0=np.random.default_rng(0).standard_normal(V))
        E = normalize(U * np.sqrt(np.maximum(s, 0.0)))
    else:
        E = np.zeros((V, 1))
    gf = []
    for p in procs:
        names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
        idxs = [node_ids[x] for x in names if x in node_ids]
        if idxs:
            EE = E[idxs]
            gf.append([float(np.linalg.norm(EE.mean(axis=0))), float(EE.max(axis=0).mean()),
                       float(np.mean([np.dot(EE[i], EE[j]) for i in range(len(EE))
                                      for j in range(i + 1, len(EE))])) if len(EE) > 1 else 0.0])
        else:
            gf.append([0.0, 0.0, 0.0])
    return np.asarray(gf)


def run_loco_year(year):
    procs, bids, wins = load_year(year)
    X, texts, y, clusters = build_features(procs, bids, wins)
    split = int(len(procs) * 0.7)
    ytr, yte = y[:split], y[split:]
    out = dict(year=year, n_train=split, n_test=len(procs) - split,
               pos_train=int(ytr.sum()), pos_test=int(yte.sum()), clusters={})
    print(f"year {year} n={len(procs)} split={split} pos_test={int(yte.sum())}", flush=True)
    for k in KEYWORDS:
        hit_tr = np.asarray([1 if k in c.split("|") else 0 for c in clusters[:split]])
        keep = np.where(hit_tr == 0)[0]
        hit_te = np.asarray([1 if k in c.split("|") else 0 for c in clusters[split:]])
        if ytr[keep].sum() == 0:
            out["clusters"][k] = dict(error="no remaining training positives")
            continue
        # scale on kept training rows only
        sc = StandardScaler().fit(X[keep])
        Xs = sc.transform(X)
        # graph rebuilt on kept training rows; aggregate for all rows
        G = build_graph(procs, bids, keep)
        gs = StandardScaler().fit(G[keep])
        Gs = gs.transform(G)
        # tfidf on kept training rows; centroid over remaining positives
        vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
        keep_texts = [texts[i] for i in keep]
        vec.fit(keep_texts)
        Ttr = vec.transform([texts[i] for i in range(split)])
        Tte = vec.transform([texts[i] for i in range(split, len(procs))])
        pos_keep = [j for j, i in enumerate(keep) if y[i] == 1]
        cn = np.asarray(Ttr[pos_keep].mean(axis=0)); cn = cn / (np.linalg.norm(cn) + 1e-9)
        sem_tr = np.asarray(normalize(Ttr) @ cn.T).ravel().reshape(-1, 1)
        sem_te = np.asarray(normalize(Tte) @ cn.T).ravel().reshape(-1, 1)
        Xtr = np.hstack([Xs[keep], Gs[keep], sem_tr[keep]])
        Xte = np.hstack([Xs[split:], Gs[split:], sem_te])
        p = np.zeros(len(yte))
        for sd in SEEDS:
            m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
            m.fit(Xtr, ytr[keep]); p += m.predict_proba(Xte)[:, 1]
        p /= len(SEEDS)
        order = np.argsort(-p)
        top500 = set(order[:500].tolist())
        held = np.where(hit_te == 1)[0]
        hit500 = float(np.mean([1 if i in top500 else 0 for i in held])) if len(held) else None
        # rank percentile of held-out tenders (1=best); fraction of all test scored below
        ranks = np.empty(len(p), dtype=float)
        ranks[order] = np.arange(len(p))
        pct = float(np.mean(1.0 - ranks[held] / max(len(p), 1))) if len(held) else None
        out["clusters"][k] = dict(
            n_held_test=int(len(held)), n_removed_train=int(hit_tr.sum()),
            auc=round(float(roc_auc_score(yte, p)), 4) if len(set(yte.tolist())) > 1 else None,
            ap=round(float(average_precision_score(yte, p)), 4),
            hit_at_500=round(hit500, 4) if hit500 is not None else None,
            mean_score_percentile=round(pct, 4) if pct is not None else None,
            top500_positive_fraction=round(float(yte[order[:500]].mean()), 4))
        print(f"  {k}: {out['clusters'][k]}", flush=True)
    return out


def main():
    R = {}
    for yr in (2022, 2023, 2024):
        R[str(yr)] = run_loco_year(yr)
    (OUT / "p12_multiyear_loco.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", flush=True)


if __name__ == "__main__":
    main()