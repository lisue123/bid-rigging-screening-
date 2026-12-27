# -*- coding: utf-8 -*-
"""P10 reviewer-response experiments on the 2025 main split.

Covers:
  A. cluster-robust bootstrap / leave-one-cluster-out / cluster-macro AP
  B. graph variants: raw W, symmetric degree-normalized W, sign-invariant max,
     degree-only baseline, random SVD sign flips
  C. PU-learning baselines: weighted LR, bagging PU, biased SVM, co-occurrence-only LR
  D. negative controls: random labels, permuted graph rows
  E. hyperparameter sensitivity: emb dim, graph agg, TF-IDF size, GBT iterations
  F. decision-utility / calibration metrics and PR/recall/lift at fixed depths
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, hstack as sphstack
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
SEEDS = [42, 1, 7, 13, 2026]
HP_SEEDS = [42, 1, 7]


def open_csv(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def canon(name):
    sides = [s.strip() for s in name.split("|") if s.strip()]
    return (sides[-1] if sides else name).upper()


def tender_clusters(names):
    hit = set()
    for x in names:
        u = (x or "").upper()
        for k in CLUSTER_KEYWORDS:
            if k in u:
                hit.add(k)
    return "|".join(sorted(hit)) if hit else ""


def fit_gbt_ens(Xtr, ytr, Xte, seeds, max_iter=300):
    p = np.zeros(len(Xte), dtype=float)
    for sd in seeds:
        m = HistGradientBoostingClassifier(random_state=sd, max_iter=max_iter)
        m.fit(Xtr, ytr)
        p += m.predict_proba(Xte)[:, 1]
    return p / len(seeds)


def fit_lr_ens(Xtr, ytr, Xte, seeds, C=1.0):
    p = np.zeros(Xte.shape[0], dtype=float)
    for sd in seeds:
        m = LogisticRegression(C=C, max_iter=2000, random_state=sd, solver="liblinear")
        m.fit(Xtr, ytr)
        p += m.predict_proba(Xte)[:, 1]
    return p / len(seeds)


def eval_score(y, p):
    o = np.argsort(-p)
    n = len(y)
    out = dict(
        auc=round(float(roc_auc_score(y, p)), 4) if len(set(y.tolist())) > 1 else None,
        ap=round(float(average_precision_score(y, p)), 4),
        base_rate=round(float(y.mean()), 4),
        n=int(n), n_pos=int(y.sum()),
    )
    npos = max(int(y.sum()), 1)
    for k in (50, 100, 500, 1000):
        kk = min(k, n)
        tp = float(y[o[:kk]].sum())
        out[f"precision@{k}"] = round(tp / kk, 4) if kk else None
        out[f"recall@{k}"] = round(tp / npos, 4) if npos else None
        out[f"lift@{k}"] = round((tp / kk) / max(float(y.mean()), 1e-12), 2) if kk else None
    return out


def paired_boot_tender(y, a, b, rng, B=1000):
    dap, dauc = [], []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(y[idx]):
            dap.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
            dauc.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    def sm(obs, d):
        d = np.asarray(d)
        return dict(point=round(float(obs), 4),
                    ci95=[round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                    p_one_sided=round(float((d <= 0).mean()), 4),
                    p_two_sided=round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4))
    return dict(delta_ap=sm(average_precision_score(y, a) - average_precision_score(y, b), dap),
                delta_auc=sm(roc_auc_score(y, a) - roc_auc_score(y, b), dauc),
                n_boot=B, seed=0)


def cluster_boot(y, a, b, clusters, rng, B=1000):
    """Stratified positive-cluster bootstrap: resample positive-cluster groups
    with replacement; negatives are resampled iid to keep the negative pool size."""
    pos_groups = sorted(set(c for c, yy in zip(clusters, y) if yy == 1 and c))
    idx_by = {g: np.where((y == 1) & (np.asarray(clusters) == g))[0] for g in pos_groups}
    neg_idx = np.where(y == 0)[0]
    if not pos_groups or len(neg_idx) == 0:
        return dict(error="no positive clusters or negatives")
    dap, dauc = [], []
    for _ in range(B):
        chosen = rng.choice(pos_groups, size=len(pos_groups), replace=True)
        pos_sel = np.concatenate([idx_by[g] for g in chosen])
        neg_sel = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([pos_sel, neg_sel])
        yy = y[idx]
        if 0 < yy.sum() < len(yy):
            dap.append(average_precision_score(yy, a[idx]) - average_precision_score(yy, b[idx]))
            dauc.append(roc_auc_score(yy, a[idx]) - roc_auc_score(yy, b[idx]))
    def sm(obs, d):
        d = np.asarray(d)
        return dict(point=round(float(obs), 4),
                    ci95=[round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                    p_one_sided=round(float((d <= 0).mean()), 4),
                    p_two_sided=round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4))
    return dict(delta_ap=sm(average_precision_score(y, a) - average_precision_score(y, b), dap),
                delta_auc=sm(roc_auc_score(y, a) - roc_auc_score(y, b), dauc),
                n_boot=int(len(dap)), seed=0, pos_groups=pos_groups,
                group_counts={g: int(len(v)) for g, v in idx_by.items()})


def build_graph_suite(procs, bids_by_proc, train_idx, dim=32):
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
    W = csr_matrix((v, (r, c)), shape=(V, V), dtype=float)
    deg = np.asarray(W.sum(axis=1)).ravel()

    def emb_of(M, k):
        if V <= k + 1:
            return np.zeros((V, 1))
        U, s, _ = svds(M, k=k, v0=np.random.default_rng(0).standard_normal(V))
        return normalize(U * np.sqrt(np.maximum(s, 0.0)))

    def aggs(E, mode="raw"):
        feats = []
        for p in procs:
            names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
            idxs = [node_ids[x] for x in names if x in node_ids]
            if not idxs:
                feats.append([0.0, 0.0, 0.0])
                continue
            EE = E[idxs]
            nm = float(np.linalg.norm(EE.mean(axis=0)))
            if mode == "raw":
                mx = float(EE.max(axis=0).mean())
            elif mode == "absmax":
                mx = float(np.abs(EE).max(axis=0).mean())
            else:
                mx = float(EE.max(axis=0).mean())
            if len(idxs) > 1:
                # mean pairwise dot over upper triangle
                s = float(np.mean([np.dot(EE[i], EE[j]) for i in range(len(EE))
                                   for j in range(i + 1, len(EE))]))
            else:
                s = 0.0
            feats.append([nm, mx, s])
        return np.asarray(feats)

    E_raw = emb_of(W, dim)
    inv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    Dinv = diags(inv)
    S = Dinv @ W @ Dinv
    E_sym = emb_of(S, dim)

    out = dict(
        raw=aggs(E_raw, "raw"),
        absmax=aggs(E_raw, "absmax"),
        sym=aggs(E_sym, "raw"),
        E_raw=E_raw,
        node_ids=node_ids,
        deg=deg,
        V=V,
        pairs=len(pair_local),
    )
    # degree-only baseline
    degf = []
    for p in procs:
        names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
        dd = [deg[node_ids[x]] for x in names if x in node_ids]
        if dd:
            l = np.log1p(np.asarray(dd))
            if len(l) > 1:
                pair = float(np.mean([l[i] * l[j] for i in range(len(l)) for j in range(i + 1, len(l))]))
            else:
                pair = 0.0
            degf.append([float(l.mean()), float(l.max()), pair])
        else:
            degf.append([0.0, 0.0, 0.0])
    out["degree"] = np.asarray(degf)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default=r"D:\豆包工作\电子招投标\预实验\补数")
    ap.add_argument("--prefix", default="全量2025_chilecompra")
    ap.add_argument("--outdir", default=r"D:\豆包工作\电子招投标\仓库\results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    R = {}

    procs = list(csv.DictReader(open_csv(base / args.prefix / "processes.csv.gz")))
    bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_csv(base / args.prefix / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    n = len(procs)
    split = int(n * 0.7)
    print(f"loaded n={n} split={split}", flush=True)

    part_hist, win_hist, buyer_hist, pair_hist = (defaultdict(int) for _ in range(4))
    rows, texts, labels, clusters_all, buyers = [], [], [], [], []
    names_by_proc = {}
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        names_by_proc[p["ocid"]] = names
        nb = len(names) or max(int(p["n_bidders"]), 1)
        parts = [part_hist[x] for x in names] or [0]
        wr = [(win_hist[x] / part_hist[x]) if part_hist[x] else 0.0 for x in names]
        max_pair = sum_pair = npair = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                sum_pair += c
                npair += 1
                if c > max_pair:
                    max_pair = c
        rows.append(dict(n_bidders=float(nb), mean_part=float(np.mean(parts)) if parts else 0.0,
                         max_part=float(np.max(parts)) if parts else 0.0,
                         mean_winrate=float(np.mean(wr)) if wr else 0.0,
                         max_pair=float(max_pair), mean_pair=float(sum_pair / npair) if npair else 0.0,
                         buyer_procs=float(buyer_hist.get(p["buyer_id"], 0))))
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        labels.append(1 if any(x and any(k in x.upper() for k in CLUSTER_KEYWORDS) for x in names) else 0)
        clusters_all.append(tender_clusters(names))
        buyers.append(p["buyer_id"])
        wset = winner_by_proc.get(p["ocid"], set())
        for x in names:
            part_hist[x] += 1
            if x in wset:
                win_hist[x] += 1
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair_hist[tuple(sorted((names[i], names[j])))] += 1
        if p["buyer_id"]:
            buyer_hist[p["buyer_id"]] += 1
    y = np.asarray(labels)
    ytr, yte = y[:split], y[split:]
    clusters_te = clusters_all[split:]
    print(f"pos={int(y.sum())} test_pos={int(yte.sum())}", flush=True)

    num_keys = ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair", "mean_pair", "buyer_procs"]
    X_num = np.asarray([[r[k] for k in num_keys] for r in rows], dtype=float)
    sc = StandardScaler(); X_num[:split] = sc.fit_transform(X_num[:split]); X_num[split:] = sc.transform(X_num[split:])

    Gsuite = build_graph_suite(procs, bids_by_proc, range(split), dim=32)
    print(f"graph nodes={Gsuite['V']} pairs={Gsuite['pairs']}", flush=True)

    def scaled_graph(G):
        s = StandardScaler().fit(G[:split])
        return s.transform(G)

    # category anchor
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xtr_txt = vec.fit_transform(texts[:split]); Xte_txt = vec.transform(texts[split:])
    pos_tr = ytr == 1
    cn = np.asarray(Xtr_txt[pos_tr].mean(axis=0)); cn = cn / (np.linalg.norm(cn) + 1e-9)
    sem = np.concatenate([np.asarray(normalize(Xtr_txt) @ cn.T).ravel(),
                          np.asarray(normalize(Xte_txt) @ cn.T).ravel()]).reshape(-1, 1)

    G_raw_s = scaled_graph(Gsuite["raw"])
    G_abs_s = scaled_graph(Gsuite["absmax"])
    G_sym_s = scaled_graph(Gsuite["sym"])
    G_deg_s = scaled_graph(Gsuite["degree"])

    # main scores
    p_struct = fit_gbt_ens(X_num[:split], ytr, X_num[split:], SEEDS)
    p_sg = fit_gbt_ens(np.hstack([X_num[:split], G_raw_s[:split]]), ytr,
                       np.hstack([X_num[split:], G_raw_s[split:]]), SEEDS)
    p_sgs = fit_gbt_ens(np.hstack([X_num[:split], G_raw_s[:split], sem[:split]]), ytr,
                        np.hstack([X_num[split:], G_raw_s[split:], sem[split:]]), SEEDS)
    Xlr_tr = sphstack([csr_matrix(np.hstack([X_num[:split], sem[:split]])), Xtr_txt])
    Xlr_te = sphstack([csr_matrix(np.hstack([X_num[split:], sem[split:]])), Xte_txt])
    p_lr = fit_lr_ens(Xlr_tr, ytr, Xlr_te, SEEDS)

    R["main_scores"] = dict(struct=eval_score(yte, p_struct), struct_graph=eval_score(yte, p_sg),
                            struct_graph_sem=eval_score(yte, p_sgs), lr_fusion=eval_score(yte, p_lr))

    # write score file for reproducibility
    with open(out / "p10_main_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["y", "clusters", "struct", "struct_graph", "struct_graph_sem", "lr_fusion"])
        for i in range(len(yte)):
            w.writerow([int(yte[i]), clusters_te[i], f"{p_struct[i]:.6g}", f"{p_sg[i]:.6g}",
                        f"{p_sgs[i]:.6g}", f"{p_lr[i]:.6g}"])

    # ---------- A. cluster-robust significance ----------
    rng0 = np.random.default_rng(0)
    A = dict(
        tender_boot_sg_vs_struct=paired_boot_tender(yte, p_sg, p_struct, np.random.default_rng(0), B=1000),
        cluster_boot_sg_vs_struct=cluster_boot(yte, p_sg, p_struct, clusters_te, np.random.default_rng(0), B=1000),
        cluster_boot_sgs_vs_struct=cluster_boot(yte, p_sgs, p_struct, clusters_te, np.random.default_rng(0), B=1000),
    )
    # leave one positive cluster group out
    pos_groups = sorted(set(c for c in clusters_te if c))
    lco = {}
    for g in pos_groups:
        mask_keep = ~np.asarray([(yy == 1 and g in c.split("|")) for yy, c in zip(yte, clusters_te)])
        if yte[mask_keep].sum() == 0:
            continue
        lco[g] = dict(n_pos_removed=int(((yte == 1) & (~mask_keep)).sum()),
                      struct=eval_score(yte[mask_keep], p_struct[mask_keep]),
                      struct_graph=eval_score(yte[mask_keep], p_sg[mask_keep]),
                      delta_ap=round(float(average_precision_score(yte[mask_keep], p_sg[mask_keep])
                                          - average_precision_score(yte[mask_keep], p_struct[mask_keep])), 4),
                      delta_auc=round(float(roc_auc_score(yte[mask_keep], p_sg[mask_keep])
                                           - roc_auc_score(yte[mask_keep], p_struct[mask_keep])), 4))
    A["leave_one_cluster_out"] = lco
    # cluster-macro AP: one-vs-rest each cluster larger than 4 positives
    cmacro = {}
    neg_idx = np.where(yte == 0)[0]
    for g in pos_groups:
        pos_idx = np.where(np.asarray([(yy == 1 and g in c.split("|")) for yy, c in zip(yte, clusters_te)]))[0]
        if len(pos_idx) < 5:
            continue
        sub = np.concatenate([neg_idx, pos_idx])
        cmacro[g] = dict(n_pos=int(len(pos_idx)),
                         struct_ap=round(float(average_precision_score(yte[sub], p_struct[sub])), 4),
                         struct_graph_ap=round(float(average_precision_score(yte[sub], p_sg[sub])), 4),
                         delta_ap=round(float(average_precision_score(yte[sub], p_sg[sub])
                                             - average_precision_score(yte[sub], p_struct[sub])), 4))
    A["cluster_macro_one_vs_rest"] = cmacro
    R["A_cluster_robust"] = A
    print("A done", flush=True)

    # ---------- B. graph variants / sign sensitivity ----------
    B = {}
    for tag, Gs in (("raw", G_raw_s), ("absmax", G_abs_s), ("sym_degree_norm", G_sym_s), ("degree_only", G_deg_s)):
        p = fit_gbt_ens(np.hstack([X_num[:split], Gs[:split]]), ytr,
                        np.hstack([X_num[split:], Gs[split:]]), SEEDS)
        B[tag] = eval_score(yte, p)
    # random SVD sign flips on E_raw (5 draws)
    sf = []
    Eraw = Gsuite["E_raw"]; nid = Gsuite["node_ids"]
    for draw in range(5):
        rng = np.random.default_rng(100 + draw)
        flip = rng.choice([-1.0, 1.0], size=Eraw.shape[1], replace=True)
        Ef = Eraw * flip[None, :]
        gf = []
        for p in procs:
            names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
            idxs = [nid[x] for x in names if x in nid]
            if not idxs:
                gf.append([0.0, 0.0, 0.0]); continue
            E = Ef[idxs]
            gf.append([float(np.linalg.norm(E.mean(axis=0))),
                       float(E.max(axis=0).mean()),
                       float(np.mean([np.dot(E[i], E[j]) for i in range(len(E))
                                      for j in range(i + 1, len(E))])) if len(E) > 1 else 0.0])
        Gf = np.asarray(gf)
        sg = StandardScaler().fit(Gf[:split])
        Gf = sg.transform(Gf)
        p = fit_gbt_ens(np.hstack([X_num[:split], Gf[:split]]), ytr,
                        np.hstack([X_num[split:], Gf[split:]]), [42])
        sf.append(dict(draw=draw, n_neg_sign=int((flip < 0).sum()), ap=eval_score(yte, p)["ap"],
                       auc=eval_score(yte, p)["auc"]))
    B["sign_flip_5_draws_one_model_seed"] = sf
    R["B_graph_variants"] = B
    print("B done", flush=True)

    # ---------- C. PU / graph baselines ----------
    C = {}
    Xd_tr = np.hstack([X_num[:split], G_raw_s[:split], sem[:split]])
    Xd_te = np.hstack([X_num[split:], G_raw_s[split:], sem[split:]])
    # weighted LR: balanced class weighting
    wpos = 1.0; wneg = max(float((ytr == 1).sum()) / max(float((ytr == 0).sum()), 1.0), 1e-6)
    sw = np.where(ytr == 1, wpos, wneg)
    m = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    m.fit(Xd_tr, ytr, sample_weight=sw)
    C["pu_weighted_lr"] = eval_score(yte, m.predict_proba(Xd_te)[:, 1])
    # bagging PU: 20 bags, equal positives and sampled negatives
    rng = np.random.default_rng(42)
    pos_idx = np.where(ytr == 1)[0]; neg_idx_tr = np.where(ytr == 0)[0]
    p_bag = np.zeros(len(yte))
    for b in range(20):
        neg_sub = rng.choice(neg_idx_tr, size=len(pos_idx), replace=False)
        idx = np.concatenate([pos_idx, neg_sub])
        yy = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(neg_sub))])
        mb = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
        mb.fit(Xd_tr[idx], yy)
        p_bag += mb.predict_proba(Xd_te)[:, 1]
    C["pu_bagging_20"] = eval_score(yte, p_bag / 20)
    # biased SVM
    svm = LinearSVC(C=1.0, class_weight={1: 10.0, 0: 1.0}, max_iter=5000, random_state=42, dual="auto")
    svm.fit(Xd_tr, ytr)
    C["biased_svm_pos10"] = eval_score(yte, svm.decision_function(Xd_te))
    # co-occurrence-only LR
    ico = [num_keys.index(k) for k in ("n_bidders", "max_pair", "mean_pair")]
    mco = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    mco.fit(X_num[:split][:, ico], ytr)
    C["cooccurrence_only_lr"] = eval_score(yte, mco.predict_proba(X_num[split:][:, ico])[:, 1])
    # graph-only GBT (no structural features)
    p_go = fit_gbt_ens(G_raw_s[:split], ytr, G_raw_s[split:], SEEDS)
    C["graph_only_gbt"] = eval_score(yte, p_go)
    R["C_baselines"] = C
    print("C done", flush=True)

    # ---------- D. negative controls ----------
    D = {}
    # random label
    rnd = []
    for sd in SEEDS:
        rng = np.random.default_rng(1000 + sd)
        ysh = rng.permutation(ytr)
        p = fit_gbt_ens(np.hstack([X_num[:split], G_raw_s[:split]]), ysh,
                        np.hstack([X_num[split:], G_raw_s[split:]]), [sd])
        rnd.append(eval_score(yte, p))
    D["random_train_labels"] = rnd
    # permuted graph node rows: shuffle graph feature rows relative to tenders (train+test separately within each split)
    permres = []
    for sd in SEEDS:
        rng = np.random.default_rng(2000 + sd)
        gtr = G_raw_s[:split].copy(); gte = G_raw_s[split:].copy()
        rng.shuffle(gtr, axis=0); rng.shuffle(gte, axis=0)
        p = fit_gbt_ens(np.hstack([X_num[:split], gtr]), ytr,
                        np.hstack([X_num[split:], gte]), [sd])
        permres.append(eval_score(yte, p))
    D["permuted_graph_features"] = permres
    R["D_negative_controls"] = D
    print("D done", flush=True)

    # ---------- E. hyperparameter sensitivity ----------
    E = {}
    # graph agg variants already in B; embedding dims
    dim_res = {}
    for d in (8, 16, 32, 64):
        Gs_d = G_raw_s if d == 32 else None
        if d != 32:
            G0 = build_graph_suite(procs, bids_by_proc, range(split), dim=d)["raw"]
            Gs_d = scaled_graph(G0)
        p = fit_gbt_ens(np.hstack([X_num[:split], Gs_d[:split]]), ytr,
                        np.hstack([X_num[split:], Gs_d[split:]]), HP_SEEDS)
        dim_res[str(d)] = eval_score(yte, p)
    E["embedding_dim"] = dim_res
    # TF-IDF size
    tf_res = {}
    for mf in (10000, 50000):
        if mf == 50000:
            s = sem.ravel()
        else:
            v2 = TfidfVectorizer(max_features=mf, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
            Ttr = v2.fit_transform(texts[:split]); Tte = v2.transform(texts[split:])
            c2 = np.asarray(Ttr[pos_tr].mean(axis=0)); c2 = c2 / (np.linalg.norm(c2) + 1e-9)
            s = np.concatenate([np.asarray(normalize(Ttr) @ c2.T).ravel(),
                                np.asarray(normalize(Tte) @ c2.T).ravel()])
        p = fit_gbt_ens(np.hstack([X_num[:split], G_raw_s[:split], s[:split, None]]), ytr,
                        np.hstack([X_num[split:], G_raw_s[split:], s[split:, None]]), HP_SEEDS)
        tf_res[str(mf)] = eval_score(yte, p)
    E["tfidf_max_features"] = tf_res
    # GBT iterations
    gb_res = {}
    for mi in (100, 300, 500):
        p = fit_gbt_ens(np.hstack([X_num[:split], G_raw_s[:split]]), ytr,
                        np.hstack([X_num[split:], G_raw_s[split:]]), HP_SEEDS, max_iter=mi)
        gb_res[str(mi)] = eval_score(yte, p)
    E["gbt_max_iter"] = gb_res
    R["E_hyperparam_sensitivity"] = E
    print("E done", flush=True)

    # ---------- F. decision utility / calibration ----------
    F = {}
    F["main"] = eval_score(yte, p_sgs)
    # calibration: Brier, reliability bins
    F["brier_struct_graph_sem"] = round(float(brier_score_loss(yte, p_sgs)), 4)
    bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for j in range(10):
        mask = (p_sgs >= edges[j]) & (p_sgs < edges[j + 1] + (1e-12 if j == 9 else 0))
        if mask.sum() >= 5:
            bins.append(dict(lo=float(edges[j]), hi=float(edges[j + 1]), n=int(mask.sum()),
                             mean_pred=round(float(p_sgs[mask].mean()), 4),
                             empirical=round(float(yte[mask].mean()), 4)))
    F["reliability_bins"] = bins
    # operational decision table: net benefit at value:cost ratios
    dec = {}
    for k in (50, 100, 500, 1000):
        tp = float(yte[np.argsort(-p_sgs)[:k]].sum())
        dec[str(k)] = dict(tp=tp, precision=round(tp / k, 4), recall=round(tp / max(int(yte.sum()), 1), 4),
                           break_even_value_cost=round(float(k / tp), 2) if tp > 0 else None,
                           net_at_value10_cost1=round(10 * tp - k, 1))
    F["decision_table"] = dec
    R["F_decision_calibration"] = F
    print("F done", flush=True)

    (out / "p10_reviewer_experiments.json").write_text(json.dumps(R, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print("SAVED", out / "p10_reviewer_experiments.json", flush=True)


if __name__ == "__main__":
    main()