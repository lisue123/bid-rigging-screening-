# -*- coding: utf-8 -*-
"""P8: OECD 红旗规则基线 (transparent, leakage-safe)。
规则 (阈值全部由训练段分位数/固定值确定, 不接触测试段):
  F1  max_pair   >= 训练段 q90   (成员对历史最高共现次数异常高)
  F2  mean_pair  >= 训练段 q90   (成员对平均共现次数异常高)
  F3  mean_winrate >= 0.5 且 mean_part >= 5  (持续高胜率的稳定赢家组合)
  F4  n_bidders  <= 训练段 q10   (异常少的投标人数)
得分 = 触发红旗数 (0-4), 平手按 max_pair 原始值降序打破。
报告 AUC / AP / p@k。与 P3 同款切分与特征定义 (含 is_winner 中标率)。
"""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(r"D:\豆包工作\电子招投标\预实验\补数")
PREFIX = "全量2025_chilecompra"
CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]


def open_csv(p):
    if str(p).endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="ignore")
    return open(p, encoding="utf-8", errors="ignore")


def is_cluster(name):
    u = name.upper()
    return any(k in u for k in CLUSTER_KEYWORDS)


procs = list(csv.DictReader(open_csv(BASE / PREFIX / "processes.csv.gz")))
bids_by_proc, winner_by_proc = defaultdict(list), defaultdict(set)
for r in csv.DictReader(open_csv(BASE / PREFIX / "bids.csv.gz")):
    bids_by_proc[r["ocid"]].append(r["tenderer_name"])
    if r["is_winner"] == "1":
        winner_by_proc[r["ocid"]].add(r["tenderer_name"])
procs.sort(key=lambda p: p["tender_period_end"] or "")
n = len(procs)
split = int(n * 0.7)

part_hist, win_hist, buyer_hist = defaultdict(int), defaultdict(int), defaultdict(int)
pair_hist = defaultdict(int)
rows = []
for p in procs:
    names = bids_by_proc.get(p["ocid"], [])
    nb = len(names) or max(int(p["n_bidders"]), 1)
    parts = [part_hist[x] for x in names] or [0]
    wr = [(win_hist[x] / part_hist[x]) if part_hist[x] else 0.0 for x in names]
    max_pair = 0
    sum_pair = 0
    npair = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = pair_hist[tuple(sorted((names[i], names[j])))]
            sum_pair += c
            npair += 1
            max_pair = max(max_pair, c)
    n_cluster = sum(1 for x in names if is_cluster(x))
    rows.append(dict(n_bidders=float(nb),
                     mean_part=float(np.mean(parts)) if parts else 0.0,
                     max_part=float(np.max(parts)) if parts else 0.0,
                     mean_winrate=float(np.mean(wr)) if wr else 0.0,
                     max_pair=float(max_pair),
                     mean_pair=float(sum_pair / npair) if npair else 0.0,
                     buyer_procs=float(buyer_hist.get(p["buyer_id"], 0)),
                     y=1 if n_cluster >= 1 else 0))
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

col = lambda k: np.array([r[k] for r in rows])
y = col("y")
ytr, yte = y[:split], y[split:]

# 训练段分位数阈值 (泄漏安全)
q = lambda k, p_: float(np.quantile(col(k)[:split], p_))
t_maxpair, t_meanpair, t_nb = q("max_pair", 0.90), q("mean_pair", 0.90), q("n_bidders", 0.10)

flags = {
    "F1_max_pair>=q90": col("max_pair") >= t_maxpair,
    "F2_mean_pair>=q90": col("mean_pair") >= t_meanpair,
    "F3_winrate>=0.5&part>=5": (col("mean_winrate") >= 0.5) & (col("mean_part") >= 5),
    "F4_n_bidders<=q10": col("n_bidders") <= t_nb,
}
score = np.zeros(n)
for f, m in flags.items():
    score += m.astype(float)
    print(f, "train preval:", round(float(m[:split].mean()), 4),
          "test preval:", round(float(m[split:].mean()), 4))

# 平手打破: 红旗数降序优先, 平手按 max_pair 原始值降序 (仅测试段)
s_te = score[split:]
mp_te = col("max_pair")[split:]
order_te = np.lexsort((-mp_te, s_te))  # score 升序, 平手按 max_pair 降序
o = order_te[::-1]  # 红旗数降序优先

res = dict(
    thresholds=dict(max_pair_q90=t_maxpair, mean_pair_q90=t_meanpair,
                    n_bidders_q10=t_nb),
    flag_test_prevalence={k: round(float(m[split:].mean()), 4) for k, m in flags.items()},
    auc=round(float(roc_auc_score(yte, s_te)), 4),
    ap=round(float(average_precision_score(yte, s_te)), 4),
    p50=round(float(yte[o[:50]].mean()), 4),
    p100=round(float(yte[o[:100]].mean()), 4),
    p500=round(float(yte[o[:500]].mean()), 4),
    n_flagged_ge1=int((score[split:] >= 1).sum()),
    n_flagged_ge2=int((score[split:] >= 2).sum()),
)
print(json.dumps(res, indent=2))
out = Path(r"D:\豆包工作\电子招投标\预实验\P3\results\p8_redflag_baseline.json")
out.write_text(json.dumps(res, indent=2), encoding="utf-8")
print("saved ->", out)
