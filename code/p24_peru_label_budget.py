# -*- coding: utf-8 -*-
"""Peru local-label budget curve for cross-market recalibration.

Train target-market models on the first 70% of Peru 2016 tenders using only
k labeled positives (all negatives retained), test on the chronological last 30%.
Models: struct+sem+graph (GBDT), struct+degree (GBDT), and linear fusion.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack as sph
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

sys.path.insert(0, str(Path(__file__).parent))
import p21_peru_transfer as p21

OUT = Path(r"D:\豆包工作\电子招投标\跨市场\results")
SEEDS = [42, 1, 7]
DRAWS = 3
K_LIST = [5, 10, 20, 40, 80, 177]


def fit_lr(C=1.0):
    return LogisticRegression(C=C, max_iter=2000, random_state=42, solver="liblinear")


def main():
    t0 = time.time()
    procs, bids, wins = p21.load_peru(3)
    X, texts, y, matched = p21.build_struct(procs, bids, wins, p21.peru_label)
    n = len(procs); split = int(n * 0.7)
    tr_neg = np.where(y[:split] == 0)[0]
    tr_pos = np.where(y[:split] == 1)[0]
    te = np.arange(split, n)

    # Unsupervised text representation: fit vocabulary on all Peru text, no labels.
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    Xtxt = vec.fit_transform(texts)

    # Label-free Peru graph (same as p22).
    G = p21.build_graph([(procs, bids)], dim=32, seed=0)
    gp, dp = p21.compute_graph_block(procs, bids, G)

    scaler = StandardScaler().fit(X[:split])
    Xs = scaler.transform(X)
    gsc = StandardScaler().fit(gp[:split]); gs = gsc.transform(gp)
    dsc = StandardScaler().fit(dp[:split]); ds = dsc.transform(dp)

    out = dict(protocol=dict(n=n, split=split, train_pos=int(len(tr_pos)),
                             test_n=int(len(te)), test_pos=int(y[te].sum()),
                             seeds=SEEDS, draws=DRAWS, k_list=K_LIST),
               budget={})

    for k in K_LIST:
        per_model = {m: [] for m in ["struct_sem_graph", "struct_degree", "lr_fusion"]}
        used_pos = []
        for draw in range(DRAWS):
            rng = np.random.default_rng(1000 + 37 * k + draw)
            kk = min(k, len(tr_pos))
            pos_idx = rng.choice(tr_pos, size=kk, replace=False)
            used_pos.append(kk)
            tr = np.concatenate([tr_neg, pos_idx])
            ytr = y[tr]

            # centroid from the k chosen positives only; vocabulary is unsupervised
            cen = np.asarray(Xtxt[tr][ytr == 1].mean(axis=0))
            cen = cen / (np.linalg.norm(cen) + 1e-9)
            sem_all = np.asarray(normalize(Xtxt) @ cen.T).ravel()

            A_sg = np.hstack([Xs[tr], sem_all[tr, None], gs[tr]])
            B_sg = np.hstack([Xs[te], sem_all[te, None], gs[te]])
            A_deg = np.hstack([Xs[tr], ds[tr]])
            B_deg = np.hstack([Xs[te], ds[te]])

            # GBDT ensembles over 3 seeds in this budget check
            pred_sg = p21.fit_gbt_ens(A_sg, ytr, B_sg, seeds=SEEDS)[0]
            pred_deg = p21.fit_gbt_ens(A_deg, ytr, B_deg, seeds=SEEDS)[0]
            per_model["struct_sem_graph"].append(p21.metrics(y[te], pred_sg))
            per_model["struct_degree"].append(p21.metrics(y[te], pred_deg))

            # linear fusion with sparse text features
            Ftr = sph([csr_matrix(np.hstack([Xs[tr], sem_all[tr, None]])), Xtxt[tr]])
            Fte = sph([csr_matrix(np.hstack([Xs[te], sem_all[te, None]])), Xtxt[te]])
            lr = fit_lr(); lr.fit(Ftr, ytr)
            per_model["lr_fusion"].append(p21.metrics(y[te], lr.predict_proba(Fte)[:, 1]))

        agg = {}
        for m, vals in per_model.items():
            agg[m] = dict(
                auc_mean=float(np.mean([v["auc"] for v in vals])),
                auc_std=float(np.std([v["auc"] for v in vals])),
                ap_mean=float(np.mean([v["ap"] for v in vals])),
                ap_std=float(np.std([v["ap"] for v in vals])),
                p50_mean=float(np.mean([v["p@50"] for v in vals])),
                p500_mean=float(np.mean([v["p@500"] for v in vals])),
                recall500_mean=float(np.mean([v["recall@500"] for v in vals])),
                n_runs=len(vals),
            )
            agg[m]["runs"] = [{k2: round(float(v[k2]), 4) for k2 in
                               ["auc", "ap", "p@50", "p@500", "recall@500"]} for v in vals]
        out["budget"][str(k)] = dict(n_pos_used=k, **agg)
        print(f"k={k} sg_auc={agg['struct_sem_graph']['auc_mean']:.3f} sg_ap={agg['struct_sem_graph']['ap_mean']:.3f} "
              f"deg_auc={agg['struct_degree']['auc_mean']:.3f} deg_ap={agg['struct_degree']['ap_mean']:.3f} "
              f"lr_ap={agg['lr_fusion']['ap_mean']:.3f}", flush=True)

    out["runtime_sec"] = round(time.time() - t0, 1)
    (OUT / "p24_peru_label_budget.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["budget"], ensure_ascii=False, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())