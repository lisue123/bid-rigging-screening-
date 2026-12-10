# -*- coding: utf-8 -*-
"""主配置 (Structural + graph, GBT, 5-seed ensemble) 的 p@k 补充评测。"""
import csv, gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, normalize

sys.path.insert(0, str(Path(__file__).parent))
from p6_revision import build_graph, open_csv  # noqa: E402

CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
base = Path(r"D:\豆包工作\电子招投标\预实验\补数")
prefix = "全量2025_chilecompra"

procs = list(csv.DictReader(open_csv(base / prefix / "processes.csv.gz")))
bids_by_proc = defaultdict(list)
winner_by_proc = defaultdict(set)
for r in csv.DictReader(open_csv(base / prefix / "bids.csv.gz")):
    bids_by_proc[r["ocid"]].append(r["tenderer_name"])
    if r["is_winner"] == "1":
        winner_by_proc[r["ocid"]].add(r["tenderer_name"])
procs.sort(key=lambda p: p["tender_period_end"] or "")
n = len(procs); split = int(n * 0.7)

part_hist, win_hist, buyer_hist, pair_hist = (defaultdict(int) for _ in range(4))
rows, labels = [], []
for p in procs:
    names = bids_by_proc.get(p["ocid"], [])
    nb = len(names) or max(int(p["n_bidders"]), 1)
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
    labels.append(1 if any(x and any(k in x.upper() for k in CLUSTER_KEYWORDS) for x in names) else 0)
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
y = np.array(labels); yte = y[split:]

num_keys = ["n_bidders", "mean_part", "max_part", "mean_winrate", "max_pair",
            "mean_pair", "buyer_procs"]
X_num = np.array([[r[k] for k in num_keys] for r in rows], dtype=float)
sc = StandardScaler(); X_num[:split] = sc.fit_transform(X_num[:split])
X_num[split:] = sc.transform(X_num[split:])

G = build_graph(procs, bids_by_proc, range(split))
Gs = StandardScaler().fit(G[:split]); G_all = Gs.transform(G)

Xtr = np.hstack([X_num[:split], G_all[:split]])
Xte = np.hstack([X_num[split:], G_all[split:]])
p = np.zeros(len(yte))
for sd in (42, 1, 7, 13, 2026):
    m = HistGradientBoostingClassifier(random_state=sd, max_iter=300)
    m.fit(Xtr, y[:split]); p += m.predict_proba(Xte)[:, 1]
p /= 5
order = np.argsort(-p)
res = dict(auc=round(float(__import__("sklearn.metrics", fromlist=["roc_auc_score"])
                          .roc_auc_score(yte, p)), 4),
           ap=round(float(__import__("sklearn.metrics", fromlist=["average_precision_score"])
                          .average_precision_score(yte, p)), 4),
           **{f"p@{k}": round(float(yte[order[:k]].mean()), 4) for k in (50, 100, 500)})
print(json.dumps(res))
out = Path(r"D:\豆包工作\电子招投标\预实验\P3\results\p6_primary_pk.json")
out.write_text(json.dumps(res), encoding="utf-8")
