# -*- coding: utf-8 -*-
"""Within-Peru supervised reference and target-side diagnostics.

Purpose: separate two explanations for the failed zero-shot transfer:
  (a) the seven behavioural features carry no signal in Peru, or
  (b) they carry signal but Chile-learned decision boundaries do not transfer.
Also evaluates a target-supervised graph model as an upper-bound reference.
"""
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack as sph
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize

sys.path.insert(0, str(Path(__file__).parent))
import p21_peru_transfer as p21

OUT = Path(r"D:\豆包工作\电子招投标\跨市场\results")
SEEDS = p21.SEEDS


def eval_metrics(y, s):
    return p21.metrics(y, s)


def gbt_ens(Xtr, ytr, Xte, seeds=SEEDS):
    return p21.fit_gbt_ens(Xtr, ytr, Xte, seeds)[0]


def main():
    t0 = time.time()
    p_procs, p_bids, p_wins = p21.load_peru(3)
    Xp, tp, yp, mp = p21.build_struct(p_procs, p_bids, p_wins, p21.peru_label)
    n = len(p_procs); split = int(n * 0.7)

    # domain-adapted TF-IDF semantic (fit on Peru unlabeled texts, centroid = Chile? No:
    # target-supervised reference uses Peru training positives' centroid within each fold)
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xtxt = vec.fit_transform(tp)

    # graph built on Peru only (all rows, label-free)
    G = p21.build_graph([(p_procs, p_bids)], dim=32, seed=0)
    gp, dp = p21.compute_graph_block(p_procs, p_bids, G)

    scaler = StandardScaler().fit(Xp[:split])
    Xs = scaler.transform(Xp)

    # chronological holdout
    res = dict(protocol=dict(n=n, n_pos=int(yp.sum()), split=split,
                             split_date=p_procs[split - 1]["dt"],
                             test_pos=int(yp[split:].sum())))
    res["chronological_holdout"] = {}
    Xtr, Xte = Xs[:split], Xs[split:]
    cen = np.asarray(Xtxt[:split][yp[:split] == 1].mean(axis=0))
    cen = cen / (np.linalg.norm(cen) + 1e-9)
    sem_tr = np.asarray(normalize(Xtxt[:split]) @ cen.T).ravel()
    sem_te = np.asarray(normalize(Xtxt[split:]) @ cen.T).ravel()
    gsc = StandardScaler().fit(gp[:split]); gtr, gte = gsc.transform(gp[:split]), gsc.transform(gp[split:])
    dsc = StandardScaler().fit(dp[:split]); dtr, dte = dsc.transform(dp[:split]), dsc.transform(dp[split:])

    variants = {
        "struct": (Xtr, Xte),
        "struct_sem": (np.hstack([Xtr, sem_tr[:, None]]), np.hstack([Xte, sem_te[:, None]])),
        "struct_sem_graph": (np.hstack([Xtr, sem_tr[:, None], gtr]),
                             np.hstack([Xte, sem_te[:, None], gte])),
        "struct_degree": (np.hstack([Xtr, dtr]), np.hstack([Xte, dte])),
        "sem_only": (sem_tr[:, None], sem_te[:, None]),
    }
    for tag, (a, b) in variants.items():
        if tag == "sem_only":
            score = sem_te
        else:
            score = gbt_ens(a, yp[:split], b)
        res["chronological_holdout"][tag] = eval_metrics(yp[split:], score)

    # 5-fold stratified CV on all Peru (random folds; diagnostics only)
    res["stratified_5fold"] = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tag, use_sem, use_graph, use_deg in [
        ("struct", False, False, False),
        ("struct_sem", True, False, False),
        ("struct_sem_graph", True, True, False),
        ("struct_degree", False, False, True),
    ]:
        aucs, aps = [], []
        for tr, te in skf.split(Xp, yp):
            sc = StandardScaler().fit(Xp[tr])
            a, b = sc.transform(Xp[tr]), sc.transform(Xp[te])
            if use_sem:
                cenf = np.asarray(Xtxt[tr][yp[tr] == 1].mean(axis=0))
                cenf = cenf / (np.linalg.norm(cenf) + 1e-9)
                a = np.hstack([a, np.asarray(normalize(Xtxt[tr]) @ cenf.T).ravel()[:, None]])
                b = np.hstack([b, np.asarray(normalize(Xtxt[te]) @ cenf.T).ravel()[:, None]])
            if use_graph:
                gs = StandardScaler().fit(gp[tr])
                a = np.hstack([a, gs.transform(gp[tr])]); b = np.hstack([b, gs.transform(gp[te])])
            if use_deg:
                gs = StandardScaler().fit(dp[tr])
                a = np.hstack([a, gs.transform(dp[tr])]); b = np.hstack([b, gs.transform(dp[te])])
            s = gbt_ens(a, yp[tr], b)
            aucs.append(roc_auc_score(yp[te], s)); aps.append(average_precision_score(yp[te], s))
        res["stratified_5fold"][tag] = dict(auc_mean=float(np.mean(aucs)), auc_std=float(np.std(aucs)),
                                            ap_mean=float(np.mean(aps)), ap_std=float(np.std(aps)),
                                            auc_folds=[round(float(x), 4) for x in aucs],
                                            ap_folds=[round(float(x), 4) for x in aps])

    # LR fusion with target labels, chronological holdout
    Dtr = np.hstack([Xtr, sem_tr[:, None]])
    Dte = np.hstack([Xte, sem_te[:, None]])
    Ftr = sph([csr_matrix(Dtr), Xtxt[:split]])
    Fte = sph([csr_matrix(Dte), Xtxt[split:]])
    lr = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver="liblinear")
    lr.fit(Ftr, yp[:split])
    res["chronological_holdout"]["lr_fusion"] = eval_metrics(yp[split:], lr.predict_proba(Fte)[:, 1])

    res["runtime_sec"] = round(time.time() - t0, 1)
    (OUT / "p22_peru_local_reference.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())