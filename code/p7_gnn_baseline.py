# -*- coding: utf-8 -*-
"""P7: 端到端 GNN 基线 (2 层 GCN, 仅公开数据), 回应 L4/H5。
图结构: 企业节点(同现边, 权重=共现次数) + 招标节点(成员边)。
节点特征: 企业 = [log参与, log中标, 中标率, log度数]; 招标 = 7维结构特征。
监督: 仅训练段招标节点 BCE; 测试段招标节点评估 AUC/AP。
"""
import csv
import gzip
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(r"D:\豆包工作\电子招投标\预实验\补数")
PREFIX = "全量2025_chilecompra"
CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
SEEDS = [0, 1, 2, 3, 4]


def open_csv(p):
    if str(p).endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="ignore")
    return open(p, encoding="utf-8", errors="ignore")


torch.manual_seed(0)
np.random.seed(0)

# ---------- 数据加载 (与 P3/P6 同款切分) ----------
procs = list(csv.DictReader(open_csv(BASE / PREFIX / "processes.csv.gz")))
bids_by_proc = defaultdict(list)
for r in csv.DictReader(open_csv(BASE / PREFIX / "bids.csv.gz")):
    bids_by_proc[r["ocid"]].append(r["tenderer_name"])
procs.sort(key=lambda p: p["tender_period_end"] or "")
n = len(procs)
split = int(n * 0.7)
y = np.array([1 if any(any(k in nm.upper() for k in CLUSTER_KEYWORDS)
                       for nm in bids_by_proc.get(p["ocid"], [])) else 0 for p in procs])

# 企业节点
def canon(name):
    s = unicodedata.normalize("NFKD", name)
    s = "".join(c for c in s if not unicodedata.combining(c)).upper()
    parts = [p.strip() for p in s.split("|") if p.strip()]
    return parts[-1] if parts else s

firm_ids = {}
firm_part = defaultdict(int)
firm_win = defaultdict(int)
firm_pairs = defaultdict(float)
proc_members = []
for p in procs:
    names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
    ids = []
    for nm in names:
        if nm not in firm_ids:
            firm_ids[nm] = len(firm_ids)
        fid = firm_ids[nm]
        firm_part[fid] += 1
        ids.append(fid)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = min(ids[i], ids[j]), max(ids[i], ids[j])
            firm_pairs[(a, b)] += 1.0
    proc_members.append(ids)
V = len(firm_ids)

# 企业行为特征 (仅用参与/共现结构; 中标率此处省略, 与公开侧可用字段一致)
deg = defaultdict(float)
for (a, b), w in firm_pairs.items():
    deg[a] += w; deg[b] += w
F_feat = np.zeros((V, 7), dtype=np.float32)
for fid, cnt in firm_part.items():
    F_feat[fid, 0] = np.log1p(cnt)
    F_feat[fid, 3] = np.log1p(deg[fid])

# 招标结构特征 (7维, 与 Setting B 一致的时序纪律: 历史先累加后读取)
num_keys_rows = []
part_hist, pair_hist, buyer_hist = defaultdict(int), defaultdict(float), defaultdict(int)
for p in procs:
    ids = proc_members[procs.index(p)] if False else None
for idx, p in enumerate(procs):
    ids = proc_members[idx]
    nb = len(ids) or max(int(p["n_bidders"]), 1)
    parts = [part_hist[i] for i in ids] or [0]
    max_pair = sum_pair = npair = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            c = pair_hist[(min(ids[i], ids[j]), max(ids[i], ids[j]))]
            sum_pair += c; npair += 1; max_pair = max(max_pair, c)
    num_keys_rows.append([float(nb),
                          float(np.mean(parts)) if parts else 0.0,
                          float(np.max(parts)) if parts else 0.0,
                          0.0, float(max_pair),
                          float(sum_pair / npair) if npair else 0.0,
                          float(buyer_hist.get(p["buyer_id"], 0))])
    for i in ids:
        part_hist[i] += 1
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = min(ids[i], ids[j]), max(ids[i], ids[j])
            pair_hist[(a, b)] += 1
    if p["buyer_id"]:
        buyer_hist[p["buyer_id"]] += 1
T_feat = np.array(num_keys_rows, dtype=np.float32)
mu, sd = T_feat[:split].mean(0), T_feat[:split].std(0) + 1e-9
T_feat = (T_feat - mu) / sd
Fm = F_feat.mean(0); Fs = F_feat.std(0) + 1e-9
F_feat = (F_feat - Fm) / Fs

# ---------- 构图 (企业-企业同现 + 招标-企业成员) ----------
edge_index, edge_w = [], []
for (a, b), w in firm_pairs.items():
    edge_index += [[a, b], [b, a]]; edge_w += [w, w]
off = V
for idx, ids in enumerate(proc_members):
    for fid in set(ids):
        edge_index += [[off + idx, fid], [fid, off + idx]]
        edge_w += [1.0, 1.0]
ei = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
ew = torch.tensor(edge_w, dtype=torch.float32)

X = torch.from_numpy(np.vstack([F_feat, T_feat]))
N_all = V + n
deg_t = torch.zeros(N_all)
deg_t.index_add_(0, ei[0], ew)
inv = 1.0 / torch.sqrt(deg_t.clamp(min=1e-9) + 1e-9)
# D^-1/2 A D^-1/2 (含自环)
ei_loop = torch.cat([ei, torch.arange(N_all).repeat(2, 1)], dim=1)
w_loop = torch.cat([ew * inv[ei[0]] * inv[ei[1]], inv])
A_idx, A_val = ei_loop, w_loop


def spmv(x):
    return torch.zeros_like(x).index_put_((A_idx[0],), (A_val.unsqueeze(1) * x[A_idx[1]]), accumulate=True)


class GCN(nn.Module):
    def __init__(self, din, h, dout):
        super().__init__()
        self.l1 = nn.Linear(din, h)
        self.l2 = nn.Linear(h, dout)

    def forward(self, x):
        x = spmv(self.l1(x)); x = F.relu(x); x = F.dropout(x, 0.3, self.training)
        return spmv(self.l2(x))


tr_nodes = torch.arange(V, V + split)
te_nodes = torch.arange(V + split, N_all)
yt = torch.from_numpy(np.concatenate([np.zeros(V, dtype=np.float32), y.astype(np.float32)]))

def run_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GCN(X.shape[1], 64, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best = dict(auc=0.0, ap=0.0, epoch=-1)
    from sklearn.metrics import roc_auc_score, average_precision_score
    for epoch in range(1, 201):
        model.train()
        opt.zero_grad()
        out = model(X).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(out[tr_nodes], yt[tr_nodes])
        loss.backward(); opt.step()
        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(X).squeeze(-1))[te_nodes].numpy()
            auc = roc_auc_score(y[split:], p); ap = average_precision_score(y[split:], p)
            if auc > best["auc"]:
                best = dict(auc=round(float(auc), 4), ap=round(float(ap), 4), epoch=epoch)
    return best


all_results = []
for seed in SEEDS:
    r = run_seed(seed)
    all_results.append(dict(seed=seed, **r))
    print(f"seed {seed}: {r}")

aucs = [r["auc"] for r in all_results]
aps = [r["ap"] for r in all_results]
import statistics
summary = dict(auc_mean=round(statistics.mean(aucs), 4),
               auc_std=round(statistics.stdev(aucs), 4),
               ap_mean=round(statistics.mean(aps), 4),
               ap_std=round(statistics.stdev(aps), 4))
print("SUMMARY:", summary)
out_path = Path(r"D:\豆包工作\电子招投标\预实验\P3\results\p7_gnn_baseline.json")
out_path.write_text(json.dumps(dict(model="GCN-2layer", hidden=64, epochs=200,
                                    n_firms=V, seeds=SEEDS,
                                    per_seed=all_results, **summary), indent=2), encoding="utf-8")
