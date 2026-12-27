# -*- coding: utf-8 -*-
"""Observable proxies for the reporting-mechanism condition.

The sensitivity r1(x)=P(report-named | collusion, x) is unobserved.  We report two
observable implications of non-constant reporting/label propensity:
  1. label prevalence across data-driven text categories (TF-IDF + SVD + KMeans);
  2. sanctioned/report-named supplier share across supplier-activity deciles.
Run on Chile 2025 and Peru 2016.
"""
import csv
import gzip
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(r"D:\豆包工作\电子招投标")
CHILE = ROOT / "预实验" / "补数" / "全量2025_chilecompra"
PERU = ROOT / "跨市场" / "peru"
OUT = ROOT / "跨市场" / "results"
CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]


def open_gz(p):
    return gzip.open(p, "rt", encoding="utf-8", errors="ignore")


def canon(name):
    sides = [s.strip() for s in (name or "").split("|") if s.strip()]
    return (sides[-1] if sides else (name or "")).upper()


def text_categories(texts, k=8, seed=42):
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=10, sublinear_tf=True)
    X = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=12, random_state=seed)
    Z = svd.fit_transform(X)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    lab = km.fit_predict(Z)
    terms = np.asarray(vec.get_feature_names_out())
    Xn = normalize(X)
    overall = np.asarray(Xn.mean(axis=0)).ravel()
    cluster_terms = {}
    for c in range(k):
        idx = np.where(lab == c)[0]
        mu = np.asarray(Xn[idx].mean(axis=0)).ravel() if len(idx) else np.zeros(X.shape[1])
        diff = mu - overall
        top = np.argsort(-diff)[:8]
        cluster_terms[c] = [str(terms[j]) for j in top if diff[j] > 0]
    return lab, cluster_terms


def category_summary(labels, y, cluster_terms):
    out = []
    n_pos = int(np.sum(y))
    for c in sorted(set(labels.tolist())):
        m = labels == c
        out.append(dict(cluster=int(c), n=int(m.sum()), n_pos=int(y[m].sum()),
                        prevalence=round(float(y[m].mean()), 4),
                        pos_share=round(float(y[m].sum() / max(n_pos, 1)), 4),
                        top_terms=cluster_terms[int(c)]))
    out.sort(key=lambda d: -d["prevalence"])
    prevs = [d["prevalence"] for d in out]
    overall = float(np.mean(y))
    return dict(clusters=out, min_prevalence=min(prevs), max_prevalence=max(prevs),
                max_over_overall=round(max(prevs) / max(overall, 1e-9), 2),
                top_cluster_pos_share=out[0]["pos_share"],
                top2_pos_share=round(sum(d["pos_share"] for d in out[:2]), 4))


def activity_deciles(firm_counts, firm_pos, q=10):
    firms = np.array(list(firm_counts.keys()), dtype=object)
    cnt = np.array([firm_counts[f] for f in firms], dtype=float)
    pos = np.array([int(firm_pos.get(f, 0)) for f in firms], dtype=float)
    # rank-based deciles (ties split by stable order, descriptive only)
    order = np.argsort(cnt, kind="mergesort")
    bins = np.empty(len(order), dtype=int)
    for j, idx in enumerate(order):
        bins[idx] = min(q - 1, int(j * q / len(order)))
    out = []
    for b in range(q):
        m = bins == b
        out.append(dict(decile=b + 1, n_firms=int(m.sum()),
                        min_participation=float(cnt[m].min()) if m.any() else None,
                        max_participation=float(cnt[m].max()) if m.any() else None,
                        n_flagged=int(pos[m].sum()),
                        flagged_firm_share=round(float(pos[m].mean()), 4),
                        flagged_rate=float(pos[m].mean()),
                        mean_participation=round(float(cnt[m].mean()), 2)))
    return out


def chile_diag():
    procs = list(csv.DictReader(open_gz(CHILE / "processes.csv.gz")))
    bids = list(csv.DictReader(open_gz(CHILE / "bids.csv.gz")))
    bids_by_proc = defaultdict(list)
    for b in bids:
        bids_by_proc[b["ocid"]].append(b["tenderer_name"])
    texts, y = [], []
    firm_counts, firm_pos = Counter(), defaultdict(int)
    for p in procs:
        names = bids_by_proc.get(p["ocid"], [])
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        hit = any(any(k in (x or "").upper() for k in CLUSTER_KEYWORDS) for x in names)
        y.append(1 if hit else 0)
        seen = set()
        for x in names:
            cx = canon(x)
            if cx in seen:
                continue
            seen.add(cx)
            firm_counts[cx] += 1
            if any(k in (x or "").upper() for k in CLUSTER_KEYWORDS):
                firm_pos[cx] = 1
    y = np.asarray(y)
    lab, terms = text_categories(texts)
    cat = category_summary(lab, y, terms)
    dec = activity_deciles(firm_counts, firm_pos)
    ratio = (round(dec[-1]["flagged_rate"] / dec[0]["flagged_rate"], 2)
             if dec[0]["flagged_rate"] > 0 else None)
    flagged_total = sum(d["n_flagged"] for d in dec)
    top2_share = sum(d["n_flagged"] for d in dec[-2:]) / max(flagged_total, 1)
    return dict(n=int(len(y)), n_pos=int(y.sum()), prevalence=round(float(y.mean()), 4),
                category=cat, activity_deciles=dec,
                top_vs_bottom_flagged_share_ratio=ratio,
                top_decile_n=int(dec[-1]["n_flagged"]), top_decile_n_firms=int(dec[-1]["n_firms"]),
                bottom_decile_n=int(dec[0]["n_flagged"]), bottom_decile_n_firms=int(dec[0]["n_firms"]),
                flagged_firms_total=int(flagged_total),
                top2_decile_share_of_flagged=round(float(top2_share), 4))


def peru_diag():
    procs = list(csv.DictReader(open_gz(PERU / "peru_2016_processes.csv.gz")))
    # use primary cohort with >=3 bidders and non-missing date, same as p20
    pcohort = [p for p in procs if int(p.get("n_bidders") or 0) >= 3 and (p.get("tender_period_end") or p.get("tender_period_start") or p.get("award_date"))]
    bids = list(csv.DictReader(open_gz(PERU / "peru_2016_bids.csv.gz")))
    bids_by_proc = defaultdict(list)
    flag = {}
    for b in bids:
        bids_by_proc[b["ocid"]].append(b["tenderer_name"])
        key = canon(b["tenderer_name"])
        if int(b.get("sanction_print") or 0) or int(b.get("sanction_pharma") or 0):
            flag[key] = 1
    texts, y = [], []
    firm_counts, firm_pos = Counter(), defaultdict(int)
    for p in pcohort:
        names = bids_by_proc.get(p["ocid"], [])
        texts.append((p["tender_title"] or "") + " " + (p["tender_desc"] or ""))
        y.append(int(p["label_union"]))
        seen = set()
        for x in names:
            cx = canon(x)
            if cx in seen:
                continue
            seen.add(cx)
            firm_counts[cx] += 1
            if flag.get(cx, 0):
                firm_pos[cx] = 1
    y = np.asarray(y)
    lab, terms = text_categories(texts)
    cat = category_summary(lab, y, terms)
    dec = activity_deciles(firm_counts, firm_pos)
    ratio = (round(dec[-1]["flagged_rate"] / dec[0]["flagged_rate"], 2)
             if dec[0]["flagged_rate"] > 0 else None)
    flagged_total = sum(d["n_flagged"] for d in dec)
    top2_share = sum(d["n_flagged"] for d in dec[-2:]) / max(flagged_total, 1)
    return dict(n=int(len(y)), n_pos=int(y.sum()), prevalence=round(float(y.mean()), 4),
                category=cat, activity_deciles=dec,
                top_vs_bottom_flagged_share_ratio=ratio,
                top_decile_n=int(dec[-1]["n_flagged"]), top_decile_n_firms=int(dec[-1]["n_firms"]),
                bottom_decile_n=int(dec[0]["n_flagged"]), bottom_decile_n_firms=int(dec[0]["n_firms"]),
                flagged_firms_total=int(flagged_total),
                top2_decile_share_of_flagged=round(float(top2_share), 4))


def main():
    t0 = time.time()
    res = dict(chile=chile_diag(), peru=peru_diag(), runtime_sec=None)
    res["runtime_sec"] = round(time.time() - t0, 1)
    (OUT / "p25_reporting_diagnostics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for market in ("chile", "peru"):
        r = res[market]
        print(market, "prev", r["prevalence"], "max/overall", r["category"]["max_over_overall"],
              "top2 cluster share", r["category"]["top2_pos_share"],
              "top2 firm share", r["top2_decile_share_of_flagged"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())