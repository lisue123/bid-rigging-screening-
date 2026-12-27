# -*- coding: utf-8 -*-
"""P13 P1/P2 post-processing: clean external labels, effective shards,
prevalence-adjusted metrics, and label-time-aware cross-year backtest."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(r"D:\豆包工作\电子招投标")
OUT = ROOT / "仓库" / "results"
XY = ROOT / "预实验" / "跨年补数" / "results"
OUT.mkdir(exist_ok=True)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def eval_scores(y, p):
    o = np.argsort(-p)
    n = len(y); npos = max(int(y.sum()), 1)
    out = dict(n=int(n), n_pos=int(y.sum()), prevalence=round(float(y.mean()), 4),
               auc=round(float(roc_auc_score(y, p)), 4) if len(set(y.tolist())) > 1 else None,
               ap=round(float(average_precision_score(y, p)), 4))
    for k in (50, 100, 500):
        kk = min(k, n)
        tp = float(y[o[:kk]].sum())
        out[f"precision@{k}"] = round(tp / kk, 4)
        out[f"recall@{k}"] = round(tp / npos, 4)
        out[f"lift@{k}"] = round((tp / kk) / max(float(y.mean()), 1e-12), 2)
    return out


def precision_at_recall_curve(y, p):
    """Return thresholds' (recall, precision, fpr) along the PR curve."""
    o = np.argsort(-p)
    ys = y[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    npos = max(ys.sum(), 1); nneg = max(len(ys) - ys.sum(), 1)
    return tp / npos, tp / (tp + fp), fp / nneg


def adjusted_precision_at_recall(y, p, recall_target, priors):
    rec, prec, fpr = precision_at_recall_curve(y, p)
    idx = int(np.argmax(rec >= recall_target))
    r_obs, f_obs = float(rec[idx]), float(fpr[idx])
    out = dict(recall_target=recall_target, test_recall=r_obs, test_fpr=round(f_obs, 5),
               test_precision=round(float(prec[idx]), 4))
    for pi in priors:
        den = pi * r_obs + (1 - pi) * f_obs
        out[f"precision_at_prior_{pi}"] = round(float(pi * r_obs / den), 4) if den > 0 else None
    return out


def main():
    R = {}

    # 1. Clean external strong-label summary: convicted_cartel only
    ext = load_json(XY / "external_strong_clean_results.json")
    clean = {}
    for fold, groups in ext.items():
        cc = groups.get("convicted_cartel")
        if cc:
            clean[fold] = cc
    R["external_convicted_cartel_only"] = clean
    R["external_label_independence"] = dict(
        independent_label_source="TDLC conviction records (BIOSANO, SANDERSON, FRESENIUS KABI; FAASA/PEGASUS SOUTH)",
        excluded_group="publictrail_related (same 1358 report, not independent; retained only as non-independent stress test)",
        folds_with_independent_labels=list(clean.keys()))

    # 2. Effective number of shards from p4 outputs
    fed = load_json(OUT / "p4_federated_results.json")
    def neff(sizes):
        w = np.asarray(sizes, dtype=float)
        w = w / w.sum()
        return round(float(1.0 / np.sum(w ** 2)), 3)
    eff = {}
    for tag, obj in (("bybuyer_K9", fed["A_shard_count"]["bybuyer_K9"]),
                     ("bybuyer_top8_rest", fed["E_sensitivity"]["identified_buyer"]["bybuyer_top8_rest"]),
                     ("balanced_agency_groups_K9", fed["E_sensitivity"]["identified_buyer"]["balanced_agency_groups_K9"])):
        sizes = obj.get("shard_sizes")
        eff[tag] = dict(nominal_shards=len(sizes) if sizes else None,
                        n_eff=neff(sizes) if sizes else None,
                        max_shard_share=round(max(sizes) / sum(sizes), 4) if sizes else None,
                        shard_sizes=sizes)
    eff["random_K_values"] = {k: v for k, v in fed["A_shard_count"].items() if k.startswith("random_")}
    R["federated_effective_shards"] = eff
    R["shard_fairness_note"] = ("Per-shard AUC/AP are not computed by p4; they are reported separately in "
                                "p15_federated_fairness.json. Effective-shard analysis shows real by-buyer "
                                "partitions are dominated by the rest shard, so aggregate FedAvg results should "
                                "not be read as evidence of fairness across agencies.")

    # 3. Prevalence-adjusted metrics from p10 main scores (if available)
    sp = OUT / "p10_main_scores.csv"
    if sp.exists():
        d = list(csv.DictReader(open(sp, encoding="utf-8")))
        y = np.asarray([int(r["y"]) for r in d])
        prev = {}
        for model in ("struct", "struct_graph_sem"):
            p = np.asarray([float(r[model]) for r in d])
            prev[model] = dict(
                ap=round(float(average_precision_score(y, p)), 4),
                auc=round(float(roc_auc_score(y, p)), 4),
                prior_shift=dict(
                    recall50=adjusted_precision_at_recall(y, p, 0.50, [0.01, 0.05, 0.50]),
                    recall80=adjusted_precision_at_recall(y, p, 0.80, [0.01, 0.05, 0.50])))
        R["prevalence_adjusted_main"] = prev

    # 4. Label-time-aware cross-year backtest: drop 2025 Publictrail report cluster
    # from 2023->2024 and 2024->2025 test labels.
    lt = {}
    for fname, fold in (("scores_2023_2024.csv", "2023_2024"),
                        ("scores_2024_2025.csv", "2024_2025")):
        rows = list(csv.DictReader(open(XY / fname, encoding="utf-8")))
        y_all = np.asarray([int(r["y"]) for r in rows])
        keep = np.asarray(["PUBLICTRAIL" not in (r["clusters"] or "") for r in rows])
        y = y_all[keep]
        fold_res = dict(
            n_all=int(len(y_all)), n_pos_all=int(y_all.sum()),
            n_label_time_aware=int(keep.sum()), n_pos_label_time_aware=int(y.sum()),
            n_pos_removed=int(y_all.sum() - y.sum()),
            models={})
        for model in ("struct", "struct_graph", "struct_graph_sem", "lr_fusion"):
            p_all = np.asarray([float(r[model]) for r in rows])
            p = p_all[keep]
            fold_res["models"][model] = dict(
                full=eval_scores(y_all, p_all),
                label_time_aware=eval_scores(y, p) if y.sum() > 0 else None)
        lt[fold] = fold_res
    p14p = OUT / "p14_label_time_aware.json"
    p14 = load_json(p14p) if p14p.exists() else None
    R["label_time_aware_backtest"] = dict(
        rule=("Report availability dates: 1344/1362/1365/1358 issued in 2023 (1358 on 2023-06-22); 1404 issued 2024-01-22. "
              "The original 2022->2023 fold uses the 2023 Publictrail report (Report 1358) "
              "to label both training (2022) and test (2023) tenders. p14 retrains without PUBLICTRAIL "
              "in either segment, leaving only labels available from the 2023 report set."),
        original_2023_2024_2025=lt,
        retrained_2022_2023_no_publictrail=p14)

    (OUT / "p13_p1p2_extras.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()