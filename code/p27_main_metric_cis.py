# -*- coding: utf-8 -*-
"""Absolute metric CIs for the main temporal-split scores (p10_main_scores.csv)."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(r"D:\豆包工作\电子招投标")
RES = ROOT / "仓库" / "results"
OUT = ROOT / "跨市场" / "results"
B = 2000
SEED = 0

def metrics(y, s):
    o = np.argsort(-s, kind="mergesort")
    return dict(auc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)),
                p500=float(y[o[:min(500, len(y))]].mean()))

def ci_tender(y, s):
    rng = np.random.default_rng(SEED)
    vals = {k: [] for k in ("auc", "ap", "p500")}
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        yy, ss = y[idx], s[idx]
        if 0 < yy.sum() < len(yy):
            m = metrics(yy, ss)
            for k in vals: vals[k].append(m[k])
    return {k: [float(np.percentile(vals[k], 2.5)), float(np.percentile(vals[k], 97.5))] for k in vals}

def ci_cluster(y, s, cl):
    pos_groups = sorted(set(c for c, yy in zip(cl, y) if yy == 1 and c))
    idx_by = {g: np.where((y == 1) & (cl == g))[0] for g in pos_groups}
    neg = np.where(y == 0)[0]
    rng = np.random.default_rng(SEED)
    vals = {k: [] for k in ("auc", "ap", "p500")}
    for _ in range(B):
        chosen = rng.choice(pos_groups, size=len(pos_groups), replace=True)
        pos = np.concatenate([idx_by[g] for g in chosen])
        negs = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([pos, negs])
        yy, ss = y[idx], s[idx]
        if 0 < yy.sum() < len(yy):
            m = metrics(yy, ss)
            for k in vals: vals[k].append(m[k])
    return {k: [float(np.percentile(vals[k], 2.5)), float(np.percentile(vals[k], 97.5))] for k in vals}

with open(RES / "p10_main_scores.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
y = np.asarray([int(r["y"]) for r in rows])
cl = np.asarray([r["clusters"] for r in rows])
out = {"protocol": {"n": int(len(y)), "n_pos": int(y.sum()), "B": B, "seed": SEED},
       "models": {}}
for col in ("struct", "struct_graph", "struct_graph_sem", "lr_fusion"):
    s = np.asarray([float(r[col]) for r in rows])
    out["models"][col] = {"point": metrics(y, s), "tender_ci": ci_tender(y, s), "cluster_ci": ci_cluster(y, s, cl)}
def paired(y, a, b):
    rng = np.random.default_rng(SEED)
    vals = {k: [] for k in ("auc", "ap", "p500")}
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        yy = y[idx]
        if 0 < yy.sum() < len(yy):
            ma = metrics(yy, a[idx]); mb = metrics(yy, b[idx])
            for k in vals: vals[k].append(ma[k] - mb[k])
    obs_a = metrics(y, a); obs_b = metrics(y, b)
    return {k: {"point": float(obs_a[k] - obs_b[k]),
                "ci95": [float(np.percentile(vals[k], 2.5)), float(np.percentile(vals[k], 97.5))],
                "p_two_sided": float(min(1.0, 2 * min((np.asarray(vals[k]) <= 0).mean(), (np.asarray(vals[k]) >= 0).mean())))}
            for k in vals}

scores = {c: np.asarray([float(r[c]) for r in rows]) for c in ("struct", "struct_graph", "struct_graph_sem", "lr_fusion")}
out["paired"] = {
    "primary_vs_struct": paired(y, scores["struct_graph"], scores["struct"]),
    "primary_vs_graph_sem": paired(y, scores["struct_graph"], scores["struct_graph_sem"]),
    "primary_vs_lr_fusion": paired(y, scores["struct_graph"], scores["lr_fusion"]),
}
for p in (RES / "p27_main_metric_cis.json", OUT / "p27_main_metric_cis.json"):
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("paired")
print(json.dumps(out["paired"], ensure_ascii=False, indent=2))
