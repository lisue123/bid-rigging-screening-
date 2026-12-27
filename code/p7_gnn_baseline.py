# -*- coding: utf-8 -*-
"""P7: 端到端 GNN 基线 (2 层 GCN, 仅公开数据)。

图结构: 仅由训练段构造 —— 企业节点(训练段同现边, 权重=共现次数) + 训练段招标节点(成员边)。
        测试段招标节点不参与建图, 仅带自身特征作为孤立节点(自环)送入训练好的模型评分。
节点特征: 企业 = [log 训练段参与数, log 训练段中标数, 训练段中标率, log 训练段度数, 0, 0, 0];
          招标 = 7 维结构特征 (含 mean_winrate, 严格 shift)。
监督: 仅训练段招标节点 BCE; 测试段招标节点在最后一个 epoch 评估 AUC/AP, 不做任何基于测试集的 epoch 选择。
"""
import argparse
import csv
import gzip
import json
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(r"D:\豆包工作\电子招投标\预实验\补数")
PREFIX = "全量2025_chilecompra"
CLUSTER_KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200


def open_csv(p):
    if str(p).endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="ignore")
    return open(p, encoding="utf-8", errors="ignore")


def canon(name):
    s = unicodedata.normalize("NFKD", name)
    s = "".join(c for c in s if not unicodedata.combining(c)).upper()
    parts = [p.strip() for p in s.split("|") if p.strip()]
    return parts[-1] if parts else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default=str(BASE))
    ap.add_argument("--prefix", default=PREFIX)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    base = Path(args.base)

    procs = list(csv.DictReader(open_csv(base / args.prefix / "processes.csv.gz")))
    bids_by_proc = defaultdict(list)
    winner_by_proc = defaultdict(set)
    for r in csv.DictReader(open_csv(base / args.prefix / "bids.csv.gz")):
        bids_by_proc[r["ocid"]].append(r["tenderer_name"])
        if r["is_winner"] == "1":
            winner_by_proc[r["ocid"]].add(r["tenderer_name"])
    procs.sort(key=lambda p: p["tender_period_end"] or "")
    n = len(procs)
    split = int(n * 0.7)
    y = np.array([1 if any(any(k in nm.upper() for k in CLUSTER_KEYWORDS)
                           for nm in bids_by_proc.get(p["ocid"], [])) else 0 for p in procs])

    # ---------- 企业节点 (规范化) ----------
    firm_ids = {}
    proc_members_raw = []
    proc_members_y = []
    for p in procs:
        raw = bids_by_proc.get(p["ocid"], [])
        names = [canon(x) for x in raw]
        ids = []
        for nm in names:
            if nm not in firm_ids:
                firm_ids[nm] = len(firm_ids)
            ids.append(firm_ids[nm])
        proc_members_raw.append(list(zip(names, raw)))
        proc_members_y.append(ids)
    V = len(firm_ids)

    # ---------- 训练段企业统计与同现边 (严格不含测试段招标) ----------
    firm_part = defaultdict(int)
    firm_win = defaultdict(int)
    firm_pairs = defaultdict(float)
    proc_members = []
    for idx, p in enumerate(procs):
        names = [canon(x) for x in bids_by_proc.get(p["ocid"], [])]
        winners = {canon(x) for x in winner_by_proc.get(p["ocid"], set())}
        ids = []
        for nm in names:
            fid = firm_ids[nm]
            ids.append(fid)
            if idx < split:
                firm_part[fid] += 1
                if nm in winners:
                    firm_win[fid] += 1
        if idx < split:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = min(ids[i], ids[j]), max(ids[i], ids[j])
                    firm_pairs[(a, b)] += 1.0
        proc_members.append(ids)

    deg = defaultdict(float)
    for (a, b), w in firm_pairs.items():
        deg[a] += w
        deg[b] += w
    F_feat = np.zeros((V, 7), dtype=np.float32)
    for fid, cnt in firm_part.items():
        F_feat[fid, 0] = np.log1p(cnt)
        F_feat[fid, 1] = np.log1p(firm_win[fid])
        F_feat[fid, 2] = firm_win[fid] / cnt if cnt else 0.0
        F_feat[fid, 3] = np.log1p(deg[fid])

    # ---------- 招标结构特征 (7 维, 历史严格 shift, 含 mean_winrate) ----------
    num_keys_rows = []
    part_hist, win_hist, pair_hist, buyer_hist = (defaultdict(int) for _ in range(4))
    for idx, p in enumerate(procs):
        raw_names = bids_by_proc.get(p["ocid"], [])
        ids = proc_members[idx]
        nb = len(ids) or max(int(p["n_bidders"]), 1)
        parts = [part_hist[i] for i in ids] or [0]
        wr = [(win_hist[i] / part_hist[i]) if part_hist[i] else 0.0 for i in ids]
        max_pair = sum_pair = npair = 0
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                c = pair_hist[(min(ids[i], ids[j]), max(ids[i], ids[j]))]
                sum_pair += c; npair += 1; max_pair = max(max_pair, c)
        num_keys_rows.append([float(nb),
                              float(np.mean(parts)) if parts else 0.0,
                              float(np.max(parts)) if parts else 0.0,
                              float(np.mean(wr)) if wr else 0.0,
                              float(max_pair),
                              float(sum_pair / npair) if npair else 0.0,
                              float(buyer_hist.get(p["buyer_id"], 0))])
        winners_raw = winner_by_proc.get(p["ocid"], set())
        for i, raw in zip(ids, raw_names):
            part_hist[i] += 1
            if raw in winners_raw:
                win_hist[i] += 1
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = min(ids[i], ids[j]), max(ids[i], ids[j])
                pair_hist[(a, b)] += 1
        if p["buyer_id"]:
            buyer_hist[p["buyer_id"]] += 1
    T_feat = np.array(num_keys_rows, dtype=np.float32)
    mu, sd = T_feat[:split].mean(0), T_feat[:split].std(0) + 1e-9
    zero_var_cols = [int(j) for j in range(T_feat.shape[1]) if sd[j] <= 1e-8]
    T_std = (T_feat - mu) / sd
    Fm, Fs = F_feat.mean(0), F_feat.std(0) + 1e-9
    F_feat = (F_feat - Fm) / Fs

    # ---------- 构图: 训练段企业-企业同现边 + 训练段招标-企业成员边 ----------
    edge_index, edge_w = [], []
    for (a, b), w in firm_pairs.items():
        edge_index += [[a, b], [b, a]]; edge_w += [w, w]
    off = V
    n_train_t = split
    for idx in range(n_train_t):
        for fid in set(proc_members[idx]):
            edge_index += [[off + idx, fid], [fid, off + idx]]
            edge_w += [1.0, 1.0]
    N_train = V + n_train_t
    ei = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    ew = torch.tensor(edge_w, dtype=torch.float32)
    deg_t = torch.zeros(N_train)
    deg_t.index_add_(0, ei[0], ew)
    inv = 1.0 / torch.sqrt(deg_t.clamp(min=1e-9) + 1e-9)
    ei_loop = torch.cat([ei, torch.arange(N_train).repeat(2, 1)], dim=1)
    w_loop = torch.cat([ew * inv[ei[0]] * inv[ei[1]], inv])
    A_idx, A_val = ei_loop, w_loop

    # 全节点特征: [企业 V | 招标 n]; 测试段招标节点不建边(仅自环), 仅自身特征
    X_all = torch.from_numpy(np.vstack([F_feat, T_std]))
    N_all = V + n
    A_rows = torch.cat([A_idx[0], torch.arange(V + split, N_all).repeat(2)])
    A_cols = torch.cat([A_idx[1], torch.arange(V + split, N_all).repeat(2)])
    A_vals = torch.cat([A_val, torch.ones(2 * (n - split))])

    def spmv(x):
        return torch.zeros_like(x).index_put_((A_rows,), (A_vals.unsqueeze(1) * x[A_cols]),
                                             accumulate=True)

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
        model = GCN(7, 64, 1)
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            opt.zero_grad()
            out = model(X_all).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(out[tr_nodes], yt[tr_nodes])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(X_all).squeeze(-1))[te_nodes].numpy()
        return dict(auc=round(float(roc_auc_score(y[split:], p)), 4),
                    ap=round(float(average_precision_score(y[split:], p)), 4),
                    epoch=EPOCHS)

    all_results = []
    for seed in SEEDS:
        r = run_seed(seed)
        all_results.append(dict(seed=seed, **r))
        print(f"seed {seed}: {r}")

    aucs = [r["auc"] for r in all_results]
    aps = [r["ap"] for r in all_results]
    summary = dict(auc_mean=round(statistics.mean(aucs), 4),
                   auc_std=round(statistics.stdev(aucs), 4),
                   ap_mean=round(statistics.mean(aps), 4),
                   ap_std=round(statistics.stdev(aps), 4))
    print("SUMMARY:", summary)
    outdir = Path(args.outdir) if args.outdir else Path(
        r"D:\豆包工作\电子招投标\预实验\P3\results")
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / "p7_gnn_baseline.json"
    out_path.write_text(json.dumps(dict(
        model="GCN-2layer", hidden=64, epochs=EPOCHS, n_firms=V, seeds=SEEDS,
        protocol=dict(graph="training-period tenders and their co-bidder firms only",
                      test_nodes="isolated (self-loop only), features from shifted history",
                      epoch_selection="none; final epoch (200) evaluated once",
                      firm_features="participation, wins, win-rate, degree from training tenders only",
                      zero_variance_columns=zero_var_cols),
        per_seed=all_results, **summary), indent=2), encoding="utf-8")
    print("saved ->", out_path)


if __name__ == "__main__":
    main()