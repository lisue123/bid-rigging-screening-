# -*- coding: utf-8 -*-
"""Chile -> Peru cross-market external validation.

Train on ChileCompra 2025 (weak labels from Observatorio report-named clusters),
freeze the pipeline, and rank Peru OECE 2016 tenders.  Peru labels are independent
INDECOPI sanction decisions matched by bidder name:
  * Res. 015-2021/CLC  (printing cartel, 6 sanctioned firms)
  * Res. 213-2025/CLC  (pharma cartel, first-instance, 13 firms)

Primary cohort: Peru 2016 tenders with >=3 tenderers (n=25,141; 271 union positives).
"""
import csv
import gzip
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack as sph
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize, QuantileTransformer

ROOT = Path(r"D:\豆包工作\电子招投标")
CHILE = ROOT / "预实验" / "补数" / "全量2025_chilecompra"
PERU = ROOT / "跨市场" / "peru"
OUT = ROOT / "跨市场" / "results"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 1, 7, 13, 2026]
CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
STRUCT_NAMES = ["n_bidders", "mean_part", "max_part", "mean_winrate",
                "max_pair", "mean_pair", "buyer_procs"]


def open_gz(p):
    return gzip.open(p, "rt", encoding="utf-8", errors="ignore")


def norm_ws(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def canon(name):
    sides = [s.strip() for s in (name or "").split("|") if s.strip()]
    pick = sides[-1] if sides else (name or "")
    return pick.upper()


def is_cluster(name):
    u = (name or "").upper()
    return any(k in u for k in CLUSTER_KEYWORDS)


def load_chile():
    procs = list(csv.DictReader(open_gz(CHILE / "processes.csv.gz")))
    bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_gz(CHILE / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    return procs, bids_by_proc, winner_by_proc


def load_peru(min_bidders=3):
    procs = list(csv.DictReader(open_gz(PERU / "peru_2016_processes.csv.gz")))
    bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(open_gz(PERU / "peru_2016_bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    for p in procs:
        p["dt"] = p["tender_period_end"] or p["tender_period_start"] or p["award_date"] or ""
    procs = [p for p in procs if int(p["n_bidders"]) >= min_bidders and p["dt"]]
    procs.sort(key=lambda p: p["dt"])
    return procs, bids_by_proc, winner_by_proc


def build_struct(procs, bids_by_proc, winner_by_proc, label_fn):
    part_hist, win_hist, buyer_hist = defaultdict(int), defaultdict(int), defaultdict(int)
    pair_hist = defaultdict(int)
    rows, texts, labels, matched = [], [], [], []
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        nb = len(names) or max(int(float(p.get("n_bidders") or 1)), 1)
        parts = [part_hist[x] for x in names] or [0]
        wr = [(win_hist[x] / part_hist[x]) if part_hist[x] else 0.0 for x in names]
        max_pair = 0; sum_pair = 0; npair = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = pair_hist[tuple(sorted((names[i], names[j])))]
                sum_pair += c; npair += 1
                if c > max_pair:
                    max_pair = c
        buyer = p.get("buyer_id") or ""
        rows.append([
            float(nb), float(np.mean(parts)) if parts else 0.0,
            float(np.max(parts)) if parts else 0.0,
            float(np.mean(wr)) if wr else 0.0,
            float(max_pair), float(sum_pair / npair) if npair else 0.0,
            float(buyer_hist.get(buyer, 0))])
        texts.append(((p.get("tender_title") or "") + " " +
                      (p.get("tender_desc") or "")).strip())
        y, m = label_fn(p, names)
        labels.append(int(y)); matched.append(m)
        winners = winner_by_proc.get(p["ocid"], set())
        for x in names:
            part_hist[x] += 1
            if x in winners:
                win_hist[x] += 1
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair_hist[tuple(sorted((names[i], names[j])))] += 1
        if buyer:
            buyer_hist[buyer] += 1
    return np.asarray(rows, dtype=float), texts, np.asarray(labels, dtype=int), matched


def chile_label(p, names):
    hit = any(is_cluster(x) for x in names)
    return int(hit), ""


def peru_label(p, names):
    return int(p["label_union"]), p.get("matched_firms", "")


def fit_scaler(Xtr):
    sc = StandardScaler().fit(Xtr)
    return sc


def fit_gbt_ens(Xtr, ytr, Xte, seeds=SEEDS):
    preds = []
    for sd in seeds:
        m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
        m.fit(Xtr, ytr)
        preds.append(m.predict_proba(Xte)[:, 1])
    return np.mean(preds, axis=0), preds


def fit_lr_ens(Xtr, ytr, Xte, seeds=SEEDS):
    preds = []
    for sd in seeds:
        m = LogisticRegression(C=1.0, max_iter=2000, random_state=sd, solver="liblinear")
        m.fit(Xtr, ytr)
        preds.append(m.predict_proba(Xte)[:, 1])
    return np.mean(preds, axis=0)


def metrics(y, s, k_list=(50, 100, 500, 1000)):
    y = np.asarray(y); s = np.asarray(s)
    out = dict(n=int(len(y)), n_pos=int(y.sum()), prevalence=float(y.mean()),
               auc=float(roc_auc_score(y, s)) if len(set(y)) == 2 else None,
               ap=float(average_precision_score(y, s)) if y.sum() > 0 else None)
    order = np.argsort(-s, kind="mergesort")
    for k in k_list:
        kk = min(k, len(y))
        out[f"p@{k}"] = float(y[order[:kk]].mean())
        out[f"recall@{k}"] = float(y[order[:kk]].sum() / max(y.sum(), 1))
    # median percentile of positives (100 = top)
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(len(s))
    pos = ranks[y == 1]
    out["median_pos_percentile"] = float(np.median(100.0 * (1.0 - pos / max(len(s) - 1, 1)))) if len(pos) else None
    return out


def compute_graph_block(procs, bids_by_proc, G):
    node_ids, emb, deg = G["node_ids"], G["emb"], G["deg"]
    gf, df = [], []
    for p in procs:
        names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
        idxs = [node_ids[x] for x in names if x in node_ids]
        if idxs:
            E = emb[idxs]
            gf.append([float(np.linalg.norm(E.mean(axis=0))),
                       float(E.max(axis=0).mean()),
                       float(np.mean([np.dot(E[i], E[j]) for i in range(len(E))
                                      for j in range(i + 1, len(E))])) if len(E) > 1 else 0.0])
            l = np.log1p(np.asarray([deg[i] for i in idxs]))
            pair = float(np.mean([l[i] * l[j] for i in range(len(l)) for j in range(i + 1, len(l))])) if len(l) > 1 else 0.0
            df.append([float(l.mean()), float(l.max()), pair])
        else:
            gf.append([0.0, 0.0, 0.0]); df.append([0.0, 0.0, 0.0])
    return np.asarray(gf, dtype=float), np.asarray(df, dtype=float)


def build_graph(procs_list, dim=32, seed=0):
    node_ids, pair_local = {}, defaultdict(float)
    for procs, bids_by_proc in procs_list:
        for p in procs:
            cn = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
            for x in cn:
                if x not in node_ids:
                    node_ids[x] = len(node_ids)
            for i in range(len(cn)):
                for j in range(i + 1, len(cn)):
                    a, b = node_ids[cn[i]], node_ids[cn[j]]
                    if a == b:
                        continue
                    pair_local[(min(a, b), max(a, b))] += 1.0
    V = len(node_ids)
    ri, ci, vv = [], [], []
    for (a, b), w in pair_local.items():
        ri.append(a); ci.append(b); vv.append(w)
        ri.append(b); ci.append(a); vv.append(w)
    W = csr_matrix((vv, (ri, ci)), shape=(V, V))
    U, s, _ = svds(W.astype(float), k=dim, v0=np.random.default_rng(seed).standard_normal(V))
    emb = normalize(U * np.sqrt(s))
    deg = np.asarray(W.sum(axis=1)).ravel()
    return dict(node_ids=node_ids, emb=emb, deg=deg, V=V, pairs=len(pair_local))


def cluster_bootstrap(y, score, matched, B=1000, seed=0):
    """Resample 17 positive firm clusters with replacement; positives may match >1 firm.

    A positive tender's weight is the average multiplicity (with replacement) of its
    matched firms, preserving the original number of conceptual firm clusters.
    """
    y = np.asarray(y); score = np.asarray(score)
    matched_lists = [[x for x in (m or "").split(";") if x] for m in matched]
    uniq = sorted({f for ml in matched_lists for f in ml})
    rng = np.random.default_rng(seed)
    aucs, aps = [], []
    for _ in range(B):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        counts = defaultdict(int)
        for d in draw:
            counts[uniq[d]] += 1
        w = np.ones(len(y), dtype=float)
        for i, yy in enumerate(y):
            if yy == 1:
                ml = matched_lists[i]
                if ml:
                    w[i] = float(np.mean([counts.get(f, 0) for f in ml]))
        if w[y == 1].sum() == 0:
            continue
        try:
            aucs.append(roc_auc_score(y, score, sample_weight=w))
            aps.append(average_precision_score(y, score, sample_weight=w))
        except Exception:
            continue
    def ci(a):
        a = np.asarray(a)
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]
    return dict(B=B, n_clusters=len(uniq), auc_ci=ci(aucs), ap_ci=ci(aps),
                auc_mean=float(np.mean(aucs)) if aucs else None,
                ap_mean=float(np.mean(aps)) if aps else None)


def main():
    t0 = time.time()
    print("loading Chile...", flush=True)
    c_procs, c_bids, c_wins = load_chile()
    print("loading Peru...", flush=True)
    p_procs, p_bids, p_wins = load_peru(min_bidders=3)
    Xc, tc, yc, _ = build_struct(c_procs, c_bids, c_wins, chile_label)
    Xp, tp, yp, mp = build_struct(p_procs, p_bids, p_wins, peru_label)
    split = int(len(c_procs) * 0.7)
    print(f"Chile n={len(c_procs)} pos={int(yc.sum())} split={split}; Peru n={len(p_procs)} pos={int(yp.sum())}", flush=True)

    scaler = fit_scaler(Xc[:split])
    Xc_s = scaler.transform(Xc); Xp_s = scaler.transform(Xp)

    # ---------- TF-IDF: zero-shot (Chile only) and domain-adapted (Chile+Peru unlabeled) ----------
    print("TF-IDF zero-shot...", flush=True)
    vec_z = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xc_txt_z = vec_z.fit_transform([tc[i] for i in range(split)])
    Xp_txt_z = vec_z.transform(tp)
    cen_z = np.asarray(Xc_txt_z[yc[:split] == 1].mean(axis=0))
    cen_z = cen_z / (np.linalg.norm(cen_z) + 1e-9)
    sem_c_z = np.asarray(normalize(Xc_txt_z) @ cen_z.T).ravel()
    sem_p_z = np.asarray(normalize(Xp_txt_z) @ cen_z.T).ravel()

    print("TF-IDF domain-adapted...", flush=True)
    vec_d = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    all_txt = [tc[i] for i in range(split)] + tp
    vec_d.fit(all_txt)
    Xc_txt_d = vec_d.transform([tc[i] for i in range(split)])
    Xp_txt_d = vec_d.transform(tp)
    cen_d = np.asarray(Xc_txt_d[yc[:split] == 1].mean(axis=0))
    cen_d = cen_d / (np.linalg.norm(cen_d) + 1e-9)
    sem_c_d = np.asarray(normalize(Xc_txt_d) @ cen_d.T).ravel()
    sem_p_d = np.asarray(normalize(Xp_txt_d) @ cen_d.T).ravel()

    # ---------- Graph: union of Chile training + Peru (all; transductive, label-free) ----------
    print("Graph embeddings union...", flush=True)
    G_all = build_graph([(c_procs[:split], c_bids), (p_procs, p_bids)], dim=32, seed=0)
    gc, dc = compute_graph_block(c_procs[:split], c_bids, G_all)
    gp, dp = compute_graph_block(p_procs, p_bids, G_all)
    print(f"graph nodes={G_all['V']} pairs={G_all['pairs']}", flush=True)

    # temporal-holdout graph: exclude Peru post-70% from graph construction
    p_split = int(len(p_procs) * 0.7)
    G_temp = build_graph([(c_procs[:split], c_bids), (p_procs[:p_split], p_bids)], dim=32, seed=0)
    gc_t, _ = compute_graph_block(c_procs[:split], c_bids, G_temp)
    gp_t, _ = compute_graph_block(p_procs, p_bids, G_temp)

    gcs_sc = StandardScaler().fit(gc); gcs = gcs_sc.transform(gc); gps = gcs_sc.transform(gp)
    dcs_sc = StandardScaler().fit(dc); dcs = dcs_sc.transform(dc); dps = dcs_sc.transform(dp)
    gcs_t_sc = StandardScaler().fit(gc_t); gcs_t = gcs_t_sc.transform(gc_t); gps_t = gcs_t_sc.transform(gp_t)

    models = {}
    # struct only
    models["struct"], _ = fit_gbt_ens(Xc_s[:split], yc[:split], Xp_s)
    # struct + sem zero-shot
    Zc = np.hstack([Xc_s[:split], sem_c_z[:, None]])
    Zp = np.hstack([Xp_s, sem_p_z[:, None]])
    models["struct_sem_zeroshot"], _ = fit_gbt_ens(Zc, yc[:split], Zp)
    # struct + sem domain-adapted
    Dc = np.hstack([Xc_s[:split], sem_c_d[:, None]])
    Dp = np.hstack([Xp_s, sem_p_d[:, None]])
    models["struct_sem_domadapt"], _ = fit_gbt_ens(Dc, yc[:split], Dp)
    # struct + sem + graph domain-adapted
    Gc = np.hstack([Xc_s[:split], sem_c_d[:, None], gcs])
    Gp = np.hstack([Xp_s, sem_p_d[:, None], gps])
    models["struct_sem_graph"], _ = fit_gbt_ens(Gc, yc[:split], Gp)
    # degree-only baseline
    DEc = np.hstack([Xc_s[:split], dcs])
    DEp = np.hstack([Xp_s, dps])
    models["struct_degree"], _ = fit_gbt_ens(DEc, yc[:split], DEp)
    # temporal graph variant
    GTc = np.hstack([Xc_s[:split], sem_c_d[:, None], gcs_t])
    GTp = np.hstack([Xp_s, sem_p_d[:, None], gps_t])
    models["struct_sem_graph_temp"], _ = fit_gbt_ens(GTc, yc[:split], GTp)
    # LR fusion with domain-adapted TF-IDF
    Ftr = sph([csr_matrix(Dc), Xc_txt_d])
    Fte = sph([csr_matrix(Dp), Xp_txt_d])
    models["lr_fusion"] = fit_lr_ens(Ftr, yc[:split], Fte)
    # scale-only domain adaptation: separate within-market quantile mapping
    qt_c = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0).fit(Xc[:split])
    qt_p = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0).fit(Xp)
    models["struct_quantile"] = fit_gbt_ens(qt_c.transform(Xc[:split]), yc[:split], qt_p.transform(Xp))[0]
    # score-only references
    models["sem_only"] = sem_p_d
    models["activity_only"] = Xp[:, 2]  # max prior participation count (log-free)

    # ---------- evaluation ----------
    print("evaluating...", flush=True)
    dates = np.asarray([p["dt"] for p in p_procs])
    eval_union = metrics(yp, models["struct"])  # placeholder
    res = dict(
        protocol=dict(
            chile_train_n=split, chile_train_pos=int(yc[:split].sum()),
            chile_split_date=c_procs[split - 1]["tender_period_end"],
            peru_n=len(p_procs), peru_pos_union=int(yp.sum()),
            peru_pos_print=int(sum(int(p["label_print"]) for p in p_procs)),
            peru_pos_pharma=int(sum(int(p["label_pharma"]) for p in p_procs)),
            peru_date_min=min(dates), peru_date_max=max(dates),
            graph_nodes=G_all["V"], graph_pairs=G_all["pairs"],
            tfidf_dom_vocab=len(vec_d.vocabulary_), tfidf_zero_vocab=len(vec_z.vocabulary_),
            exact_case_tender="ocds-dgv273-seacev3-265298 (CP-SM-9-2016-MINEDU/UE120-1; 22 bidders; print label=1)"),
        diagnostics=dict(
            univariate_auc_chile={n: round(float(roc_auc_score(yc[:split], Xc[:split, j])), 3)
                                  for j, n in enumerate(STRUCT_NAMES)},
            univariate_auc_peru={n: round(float(roc_auc_score(yp, Xp[:, j])), 3)
                                 for j, n in enumerate(STRUCT_NAMES)},
            chile_mean={n: round(float(Xc[:split, j].mean()), 2) for j, n in enumerate(STRUCT_NAMES)},
            peru_mean={n: round(float(Xp[:, j].mean()), 2) for j, n in enumerate(STRUCT_NAMES)}),
        union={}, print_only={}, pharma_only={}, temporal_holdout={})

    for tag, score in models.items():
        res["union"][tag] = metrics(yp, score)
        for name, col in (("print_only", "label_print"), ("pharma_only", "label_pharma")):
            ysub = np.asarray([int(p[col]) for p in p_procs])
            keep = (ysub == 1) | (yp == 0)  # exclude other-case positives from negatives
            res[name][tag] = metrics(ysub[keep], np.asarray(score)[keep])

    # temporal holdout: last 30% by date
    t_idx = np.arange(p_split, len(p_procs))
    for tag, score in models.items():
        res["temporal_holdout"][tag] = metrics(yp[t_idx], np.asarray(score)[t_idx])

    # cluster bootstrap resampling all 17 matched firm clusters (multi-membership aware)
    matched_sets = [set(x for x in (m or "").split(";") if x) for m in mp]
    all_clusters = sorted({f for ms in matched_sets for f in ms})
    res["cluster_bootstrap"] = {}
    for tag in ["struct", "struct_sem_domadapt", "struct_sem_graph", "struct_degree",
                "lr_fusion", "struct_quantile", "sem_only"]:
        res["cluster_bootstrap"][tag] = cluster_bootstrap(yp, models[tag], mp, B=1000, seed=0)
    res["cluster_bootstrap"]["clusters"] = all_clusters

    # leave-one-firm-out for primary analog, struct and degree-only
    lofo = {}
    for tag in ["struct", "struct_sem_graph", "struct_degree", "sem_only"]:
        order = np.argsort(-np.asarray(models[tag]), kind="mergesort")
        top500 = set(order[:500].tolist())
        tmp = {}
        for c in all_clusters:
            drop = np.asarray([(yy == 1 and c in matched_sets[i])
                               for i, yy in enumerate(yp)])
            keep = ~drop
            if yp[keep].sum() < 5 or drop.sum() == 0:
                continue
            tmp[c] = metrics(yp[keep], np.asarray(models[tag])[keep])
            tmp[c]["firm_n_pos"] = int(drop.sum())
            tmp[c]["firm_recall@500"] = float(sum(1 for i in np.where(drop)[0] if i in top500) / max(drop.sum(), 1))
        lofo[tag] = tmp
    res["leave_one_firm_out"] = lofo

    # per-firm recall on full eval, using all matched firms (not only primary)
    perfirm = {}
    for tag in ["struct_sem_graph", "struct_degree", "lr_fusion", "sem_only"]:
        order = np.argsort(-np.asarray(models[tag]), kind="mergesort")
        top = {k: set(order[:k].tolist()) for k in (50, 100, 500, 1000)}
        d = {}
        for c in all_clusters:
            idx = [i for i, (yy, ms) in enumerate(zip(yp, matched_sets)) if yy == 1 and c in ms]
            if not idx:
                continue
            d[c] = dict(n=len(idx), **{f"recall@{k}": float(sum(1 for i in idx if i in top[k]) / max(len(idx), 1))
                                       for k in (50, 100, 500, 1000)})
        perfirm[tag] = d
    res["per_firm_recall"] = perfirm

    local_ref = OUT / "p22_peru_local_reference.json"
    if local_ref.exists():
        res["within_peru_supervised_reference"] = json.loads(local_ref.read_text(encoding="utf-8"))

    res["runtime_sec"] = round(time.time() - t0, 1)
    (OUT / "p20_peru_transfer.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    # per-tender score table for audit
    with gzip.open(OUT / "p20_peru_scores.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ocid", "official_number", "date", "buyer_id", "n_bidders",
                    "label_print", "label_pharma", "label_union", "matched_firms",
                    "struct", "struct_sem_zeroshot", "struct_sem_domadapt", "struct_sem_graph",
                    "struct_degree", "struct_sem_graph_temp", "lr_fusion", "sem_only",
                    "struct_quantile"])
        for i, p in enumerate(p_procs):
            w.writerow([p["ocid"], p["official_number"], p["dt"], p["buyer_id"], p["n_bidders"],
                        p["label_print"], p["label_pharma"], p["label_union"], p["matched_firms"]]
                       + [round(float(models[t][i]), 6) for t in
                          ["struct", "struct_sem_zeroshot", "struct_sem_domadapt", "struct_sem_graph",
                           "struct_degree", "struct_sem_graph_temp", "lr_fusion", "sem_only",
                           "struct_quantile"]])
    print(json.dumps({k: res[k] for k in ["protocol", "union", "temporal_holdout"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())