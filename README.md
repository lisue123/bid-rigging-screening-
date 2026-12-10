# Reproducibility package

Manuscript: *"A graph-enhanced multi-signal method for bid-rigging screening over open procurement data"* (submission to **Digital Engineering**).

All experiments run on CPU (scikit-learn 1.9.1, scipy 1.18, numpy, pypdf; PyTorch 2.15 CPU for the GCN baseline). The tabular pipeline takes roughly ten minutes per full pass; the five-seed GCN baseline adds roughly half an hour. Python >= 3.11.

## Contents

| Path | Description |
|---|---|
| `code/p2_baseline.py` | P2 open-side baseline (Setting A/B: structural + tender-side category signal) |
| `code/p3_main.py` | P3 main experiments: temporal split, co-occurrence graph spectral embedding, semantic anchor, ablations, report-named-tender extraction (M2) |
| `code/p4_federated.py` | P4 federated extension: buyer-sharded (9-shard grouping) / per-agency fragmentation / random-IID / Dirichlet shards; one-shot exact averaging and multi-round SGD FedAvg |
| `code/p6_revision.py` | Revision experiments: leave-one-cluster-out (RQ5), novelty stratification, IsolationForest contamination sweep, unsupervised category ablation, paired-bootstrap significance, per-month robustness, by-buyer shard sizes |
| `code/p6_primary_pk.py` | Primary-configuration p@k (5-seed ensemble) |
| `code/p7_gnn_baseline.py` | End-to-end 2-layer GCN baseline over the same co-occurrence graph (5 seeds, final-epoch evaluation) |
| `code/p8_redflag_baseline.py` | OECD-style red-flag rule baseline (4 flags, training-quantile thresholds) |
| `code/audit_labels.py` | Label-matching audit: stratified sample verification (M2) and full verification of report-named tender codes (M3) |
| `code/make_fig1.py`, `code/make_figures.py` | Paper figures |
| `seeds.json` | Every random seed / deterministic setting |
| `labels_out/labels_update.csv` | Full label-matching table (2,856 records: ocid, bid, tenderer, match type, flag, source report URL, date) |
| `labels_out/staging_candidates.tsv` | Staging candidates from the sanction-report pipeline |
| `labels_out/audit_m2_detail.csv` | Per-record verification detail for the 100-record stratified audit (verdict + evidence string) |
| `labels_out/audit_m3_detail.csv` | Per-code verification detail for all 48 extracted tender-code candidates (41 strict + 7 loose), with report-text context |
| `results/*.json` | Machine-readable results: P4 federated (incl. per-agency fragmentation), revision experiments (E1–E7), primary p@k, GCN baseline, red-flag baseline |
| `figures/*.png` | Figures 1–4 as used in the manuscript |
| `SHA256SUMS.txt` | SHA-256 of every file in this package and of the source data files |

## Data (public, not included in this package)

- ChileCompra OCDS full-year 2025 release file, Open Contracting Partnership fast-track mirror (CC0 4.0), ETL-mapped into `processes.csv.gz` + `bids.csv.gz` (45,276 tenders with >=3 bidders / 305,975 bids / 2,446 buying agencies). SHA-256 hashes in `SHA256SUMS.txt` (data section).
- Fiscalia Nacional Economica bid-rigging investigation reports (2023–2025), public documents; the five PDFs used are mirrored by URL in `labels_out/labels_update.csv` (`label_source` column).

## Reproduction

```bash
python code/p2_baseline.py   <data_dir>              # P2 baselines
python code/p3_main.py       <data_dir>              # P3 main results
python code/p4_federated.py  <data_dir> --outdir results   # P4 federated results (incl. per-agency)
python code/p6_revision.py   <data_dir> --outdir results   # LOCO, sweeps, ablations, bootstrap
python code/p6_primary_pk.py                          # primary p@k
python code/p7_gnn_baseline.py                        # GCN baseline (5 seeds)
python code/p8_redflag_baseline.py                    # red-flag rule baseline
python code/audit_labels.py                           # label audits
python code/make_figures.py   <data_dir> <fig_dir>    # figures
```

`<data_dir>` must contain `全量2025_chilecompra/{processes.csv.gz,bids.csv.gz}` and `sanctions_sources/*.pdf`.

## Verification highlights

- Label audit (Section 5.2): 100 stratified records, 80/80 matched records confirmed against report full texts (71 legal-name exact, 9 commercial-name exact); 17/20 needs-review records absent from report texts.
- Named-tender audit (Section 5.7): all 41 strictly extracted codes are genuine procurement codes (0 false positives); year distribution 2021:1 / 2022:17 / 2023:23; 3 agency codes (750775, 2712, 1383) absent from the snapshot; looser extraction adds 7 candidates, none matching — the zero-hit result is structural (retention window).
- Generalization boundary (Section 5.8): leave-one-cluster-out collapses AUC to 0.815 on the held-out dominant cluster; 25 novel-exposure positives reach 12% top-500 recall vs 81% for familiar ones.
- Baselines (Sections 5.4/5.5): end-to-end 2-layer GCN reaches AUC 0.977±0.002 / AP 0.877±0.002 (5 seeds, final-epoch); the OECD-style red-flag rule baseline reaches AUC 0.938 / AP 0.285 / p@500 = 0.052.
- Federated (Section 5.6): by-buyer 9-shard federation is lossless (ΔAUC ≈ 0); fully fragmented per-agency federation (943 shards) preserves discrimination (AUC 0.989) but degrades ranking quality (AP 0.687).
