# Reproducibility package

Manuscript: *"Graph-enhanced screening of report-named bidders in open procurement data: a leakage-safe benchmark and boundary study"* (submission to **PLOS ONE**).

All experiments run on CPU (scikit-learn 1.10.0, with the main tabular results cross-checked under 1.9.1; scipy, numpy, pypdf; PyTorch 2.16 CPU for the GCN baseline). The tabular pipeline takes roughly ten minutes per full pass; the five-seed GCN baseline is run separately and takes about twenty minutes. Python >= 3.11.

## Contents

| Path | Description |
|---|---|
| `code/etl_chilecompra.py` | ETL from the ChileCompra OCDS release file (`jsonl[.gz]`) to the `processes.csv` / `bids.csv` tables used by every experiment (tenders with >=3 bidders) |
| `code/snapshot_year_distribution.py` | Procurement-code-year (OCID year-suffix) distribution of the 45,276 snapshot tenders, reproducing the 2021-2025 counts in Section 6.4; also writes the `tender_period_start` counts; output `results/snapshot_year_distribution.json` |
| `code/p2_baseline.py` | P2 open-side baseline (Setting A/B: 7 structural features + tender-side category signal) |
| `code/p3_main.py` | P3 main experiments: temporal split, co-occurrence graph spectral embedding, semantic anchor, linear fusion rows, report-named-tender extraction |
| `code/p4_federated.py` | P4 federated extension: buyer-sharded (9-shard grouping) / per-agency fragmentation / random-IID / Dirichlet shards; one-shot local-fit averaging (Regime I), multi-round SGD FedAvg (Regime II), and buyer-id subsample sensitivities |
| `code/p6_revision.py` | Revision experiments: leave-one-cluster-out, lagged novelty stratification, IsolationForest contamination sweep, category ablation (LR and 5-seed GBT), paired-bootstrap significance on 5-seed ensembles, per-month robustness, by-buyer shard sizes |
| `code/p6_primary_pk.py` | Primary-configuration p@k (5-seed ensemble) |
| `code/p7_gnn_baseline.py` | End-to-end 2-layer GCN baseline (5 seeds, graph built from training-period tenders only, single evaluation at the final epoch) |
| `code/p8_redflag_baseline.py` | OECD-style red-flag rule baseline (4 flags, training-quantile thresholds) |
| `code/p9_extra_significance.py` | Supplemental paired-bootstrap tests (C1–C4): primary GBT vs linear fusion, per-agency federation vs centralized, balanced nine-group and top-8+rest vs centralized on the buyer-id subsample |
| `code/p10_reviewer_experiments.py` | Reviewer-round stress tests: cluster bootstrap, graph specification variants, PU/co-occurrence baselines, negative controls, hyperparameter sensitivity, decision utility and calibration |
| `code/p11_label_audit.py` | Random label audit: 100 matched, 100 needs-review, and 2,000 random-bid report-text audit samples |
| `code/p12_multiyear_loco.py` | Multi-year leave-one-cluster-out on 2022–2024 panels |
| `code/p13_p1p2_extras.py` | External clean-label analysis, effective-shard statistics, prevalence adjustment and label-time-aware backtest |
| `code/p14_label_time_aware.py` | 2022->2023 retraining without the Publictrail report (Report 1358) |
| `code/p15_federated_fairness.py` | Per-slice federated diagnostics for by-buyer and balanced nine-group partitions |
| `code/p20_peru_etl.py` | Peru OECE 2016 OCDS ETL and sanctioned-firm label matching (INDECOPI Res. 015-2021/CLC and 213-2025/CLC) |
| `code/p21_peru_transfer.py` | Chile-to-Peru frozen-model external validation, cluster bootstrap, leave-one-firm-out, per-firm recall |
| `code/p22_peru_local_reference.py` | Within-Peru supervised reference and target-side feature diagnostics |
| `code/p23_degree_residual.py` | Degree vs PPMI vs configuration-model residual topology, with absolute tender-level and five-cluster CIs and paired differences |
| `code/p24_peru_label_budget.py` | Peru local-label budget curve (k = 5 to 177 positives; LR fusion vs GBDT) |
| `code/p25_reporting_diagnostics.py` | Reporting-mechanism proxies: title-cluster prevalence and supplier-activity decile concentration, Chile and Peru |
| `code/p26_fed_bias_decomposition.py` | Decomposition of the one-shot federated averaging gap: coefficient norms, relative gaps, support-vector projection onto the total gap, and curvature surrogates |
| `code/p27_main_metric_cis.py` | Absolute tender- and cluster-level CIs for the main models plus paired differences (primary vs LR fusion, structural, graph+semantic) |
| `code/audit_labels.py` | Label-matching audit: stratified sample verification and full verification of report-named tender codes |
| `code/make_fig1.py`, `code/make_figures.py` | Paper figures |
| `seeds.json` | Every random seed / deterministic setting |
| `labels_out/labels_update.csv` | Full label-matching table (2,856 records: ocid, bid, tenderer, match type, flag, source report URL, date) |
| `labels_out/staging_candidates.tsv` | Staging candidates from the sanction-report pipeline |
| `labels_out/audit_m2_detail.csv` | Per-record verification detail for the 100-record stratified audit (verdict + evidence string) |
| `labels_out/audit_m3_detail.csv` | Per-code verification detail for all 48 extracted tender-code candidates (41 strict + 7 loose), with report-text context |
| `results/*.json` | Machine-readable results: P2 baselines, P3 main, P4 federated (incl. per-agency fragmentation and coverage counts), revision experiments, primary p@k, GCN baseline, red-flag baseline, supplemental bootstrap tests (p9), reviewer-round stress tests (p10–p13), label-time-aware retraining (p14), per-slice federated diagnostics (p15), Peru cross-market validation (p20/p22, `peru_2016_labels.json`), new topology/reporting-proxy/federation-decomposition outputs (p23–p26), `p23_scores.csv`, and main-metric CIs (p27, `p27_main_metric_cis.json`) |
| `figures/*.png` | Figures as used in the manuscript (PNG + SVG sources) |
| `SHA256SUMS.txt` | SHA-256 of every file in this package and of the source data files |

- Degree vs residual topology (Sections 6.1 and 6.2): raw spectral adds +0.006 AP over structural in this rerun (+0.011 in the main five-seed ensemble); degree-only reaches AP 0.955 (tender 95% CI [0.936, 0.970]) and AUC 0.998 (95% CI [0.998, 0.999]). Against the separately fitted raw-spectral model, degree-only is higher at tender level (ΔAP = 0.054, 95% CI [0.039, 0.072]; five-cluster ΔAP 95% CI [-0.0635, 0.2323], p = 0.562). PPMI alone loses 0.045 AP vs degree and the configuration residual loses 0.037 AP vs degree; added to degree, PPMI gives -0.0007 AP (p = 0.798) and the residual +0.0109 AP (tender p = 0.032; five-cluster CI [-0.0127, 0.1790], p = 0.096) (`p23_degree_residual.json`).
- Reporting-mechanism diagnostics (Section 6.6, Table 6): Chile top title cluster (pharmaceuticals) has prevalence 65.2% (12.7x overall) and the top two clusters hold 39.7% of positives; all 6 matched canonical bidder-name variants (5 report-named keyword clusters) lie in the top two activity deciles. Peru top cluster prevalence 2.10% (1.95x overall), top two clusters hold 70.1% of positives, and 14/22 canonical sanctioned bidder names (63.6%) lie in the top two activity deciles; exact top vs bottom decile counts are 12/3,691 (0.325%) vs 2/3,692 (0.054%), ratio 6.0 (`p25_reporting_diagnostics.json`). These are descriptive concentration diagnostics; they do not identify r1(x) or separate reporting from true risk concentration.
- Peru local-label budget (Section 6.5; curve in S1 Appendix): with 20 randomly sampled local positives, LR fusion reaches AUC 0.881 / AP 0.197 vs frozen semantic 0.575 / 0.085; GBDT configurations reach comparable stability around k = 80 (3 draws x 3 seeds) (`p24_peru_label_budget.json`).
- Federated gap decomposition (Section 6.3, Table 2): by-buyer K=9 uses 8 shards, 31,565 rows, 1,766 positives; the averaged-to-full coefficient gap is 0.292 (3.0% of the full coefficient norm), the selected-to-full support vector has norm 0.076, and its projection onto the total gap is 2.9% (cosine -0.658; the raw squared ratio 6.8% is not additive and is retained only as `support_share_ratio_raw`). Balanced agency K=9 (17,518 rows, 1,273 positives) has zero skipped shards, coefficient gap 6.614 (69.4% of the full coefficient norm; mean coefficient norm falls from 9.54 to 3.25); scalar vs full-matrix quadratic cosine 0.944/0.940 (by-buyer) and 0.284/0.787 (balanced) (`p26_fed_bias_decomposition.json`).

## Data (public, not included in this package)

- Source release: Open Contracting Partnership publication 144 (ChileCompra), full-year 2025 file `2025.jsonl.gz`, 317,207,564 bytes, SHA-256 `41bf7eec4d4b75e2bc457a5d6905828ac7d0dd3c5509e48e04e9a5b233d8eb96`, published under CC0 1.0 (`https://data.open-contracting.org/en/publication/144/download?name=2025.jsonl.gz`).
- ETL: `python code/etl_chilecompra.py 2025.jsonl.gz --outdir data/raw --max-docs 1000000` produces `processes.csv` and `bids.csv` (the default `--max-docs 2000` is a smoke-test setting and must be raised for the full run), which are then gzipped as `processes.csv.gz` and `bids.csv.gz`. Result: 45,276 tenders with >=3 bidders, 305,975 bids, 2,446 buying agencies. SHA-256 hashes of the gzipped tables are in `SHA256SUMS.txt` (data section).
- Observatorio ChileCompra technical investigation reports (Reports 1344, 1362, 1365, 1358 issued in 2023; Report 1404 issued on 22 January 2024), public documents; the five PDFs used are mirrored by URL in `labels_out/labels_update.csv` (`label_source` column).
- Cross-market target data: Open Contracting Partnership publication 135 (Peru OECE), 2016 file `2016.jsonl.gz`, 38,861,530 bytes, SHA-256 `e5c236b1d1d68d117e40a958ae9350031609927fabdf57d712530e3eff51eb6e`, CC BY 4.0 (`https://data.open-contracting.org/en/publication/135/download?name=2016.jsonl.gz`). Independent labels are bidder-name matches to firms sanctioned in INDECOPI Res. 015-2021/CLC (printing cartel; `https://www.smv.gob.pe/ConsultasP8/temp/Resoluci%C3%B3n%20015-2021%20%20Comisi%C3%B3n%20de%20Defensa%20de%20Libre%20Competencia-INDECOPI%20%202021.pdf`) and Res. 213-2025/CLC (pharmaceutical cartel, first instance; case file `https://img.lpderecho.pe/wp-content/uploads/2025/11/Expediente-004-2024-CLC-LP-Derecho.pdf`, decision report `https://comprasestatales.org/el-indceopi-sanciona-cartel-de-medicamentos-integrado-por-13-empresas-y-5-de-sus-ejecutivos/`). Firm aliases and match counts are in `results/peru_2016_labels.json`; the labels are firm-participation, not tender-level, findings.

## Reproduction

```bash
python code/p2_baseline.py   <data_dir> --prefix 全量2025_chilecompra --outdir results
python code/p3_main.py       <data_dir> --prefix 全量2025_chilecompra --outdir results
python code/p4_federated.py  <data_dir> --prefix 全量2025_chilecompra --outdir results
python code/p6_revision.py   <data_dir> --prefix 全量2025_chilecompra --outdir results
python code/p6_primary_pk.py                          # primary p@k
python code/p7_gnn_baseline.py <data_dir> --prefix 全量2025_chilecompra
python code/p8_redflag_baseline.py                    # red-flag rule baseline
python code/p9_extra_significance.py <data_dir> --prefix 全量2025_chilecompra --outdir results
python code/p10_reviewer_experiments.py <data_dir> --prefix 全量2025_chilecompra --outdir results
python code/p11_label_audit.py
python code/p12_multiyear_loco.py
python code/p13_p1p2_extras.py
python code/p14_label_time_aware.py
python code/p15_federated_fairness.py
python code/p20_peru_etl.py                            # Peru 2016 ETL and INDECOPI firm labels
python code/p21_peru_transfer.py                       # frozen Chile -> Peru external validation
python code/p22_peru_local_reference.py                # within-Peru supervised reference
python code/audit_labels.py                           # label audits
python code/make_figures.py  <预实验_dir> <fig_dir>   # figures (reads results under <预实验_dir>/P2, P3, P4)
```

`<data_dir>` must contain `全量2025_chilecompra/{processes.csv.gz,bids.csv.gz}` and `sanctions_sources/*.pdf`. The `p20`–`p22` scripts retain the authors' absolute Windows project paths at the top (`ROOT`, `SRC`, `PERU`, `OUT`), reflecting the staged cross-market workspace; edit those four constants to relocate the Peru data/results. The frozen Chile training split uses the first 70% of the 45,276 tenders (31,693; 1,766 positives), and all Chile-fitted scalers, vocabularies, centroids, graph bases and classifiers are serialized to disk before Peru scoring.

## Sections of the manuscript and verification highlights

- Label audit (Section 5.1): 100 stratified records, 80/80 matched records confirmed against report full texts (71 legal-name exact, 9 commercial-name exact); 17/20 needs-review records absent from report texts. Expanded random audit (`p11_label_audit.json`): 100/100 matched rows exact; 24/100 needs-review rows exact; 2,000 random bids give 57 verbatim report mentions, 15 within keyword clusters and 42 outside (2.1%, Wilson 95% CI 1.56–2.83%), reported as a recall boundary rather than an estimated false-negative rate.
- Baselines and main results (Sections 6.1-6.2, Table 1): seven behavioural features alone reach AUC 0.989±0.001 / AP 0.891±0.004 (5 seeds); the primary configuration (structural + graph GBT, 5-seed ensemble) reaches AUC 0.993 / AP 0.905 / p@500 = 0.892 with tender-level 95% CIs [0.991, 0.995] / [0.878, 0.927] / [0.858, 0.922] and five-cluster CIs [0.951, 0.998] / [0.091, 0.959] / [0.016, 0.988] (`p27_main_metric_cis.json`); paired bootstrap on 5-seed ensembles gives ΔAP = +0.011, 95% CI [0.004, 0.019], one-sided p = 0.003 for structural+graph versus structural-only, but the positive-cluster bootstrap gives 95% CI [−0.0576, 0.0174], p = 0.246, and a degree-only baseline reaches AP 0.955, so the graph increment is presented as suggestive; adding the category anchor gives ΔAP = +0.0025, 95% CI [−0.0019, 0.0064], p = 0.126; the end-to-end 2-layer GCN reaches AUC 0.940±0.001 / AP 0.675±0.004 (5 seeds, train-only graph, final-epoch evaluation); the OECD-style red-flag baseline reaches AUC 0.938 / AP 0.285 / p@500 = 0.052. Supplemental paired bootstrap (`p9_extra_significance.json`): primary GBT versus linear fusion ΔAP = +0.0028, 95% CI [−0.0178, 0.0260], two-sided p = 0.838 (statistically indistinguishable);
- Federated (Section 6.3, Table 2): one-shot averaging of locally fitted logistic regressions is not the pooled MLE; across random-IID and by-buyer partitions ΔAUC stays within 0.002 of centralized training (by buyer: 0.9828 vs 0.9810 AUC, 0.9017 vs 0.9002 AP; 8 of 9 shards used, 31,565 of 31,693 rows, all 1,766 positives). The by-buyer rest shard holds 96.1% of training rows. On the 17,518 tenders with a buyer identifier, balanced agency groups (K = 9) give 0.9759 / 0.8877 against 0.9765 / 0.8821 centralized (ΔAP = +0.0057, 95% CI [−0.0035, 0.0145], p = 0.212; ΔAUC = −0.0006, 95% CI [−0.0037, 0.0023], p = 0.69); top-8+rest gives 0.9808 / 0.8852 (ΔAP = +0.0032, CI [0.0012, 0.0053]). Per-agency fragmentation (942 agency shards + 1 rest; 293 shards and 24,119 rows used) gives AUC 0.9898 / AP 0.860; per-slice diagnostics on the balanced nine-group partition cover 3,126 identified-buyer test tenders with worst-group AUC 0.916 / AP 0.868 and median 0.994 / 0.921 (ΔAP = −0.0402, 95% CI [−0.0679, −0.0128], p < 0.001; ΔAUC = +0.0088, CI [0.0037, 0.0146]).
- Named-tender audit and generalization (Section 6.4, Tables 3-4): all 41 strictly extracted codes are genuine procurement codes (0 false positives); year distribution 2021:1 / 2022:17 / 2023:23; 3 agency codes (750775, 2712, 1383) absent from the snapshot; looser extraction adds 7 candidates, none matching — the zero-hit result is structural (retention window). Leave-one-cluster-out collapses AUC to 0.815 on the held-out dominant cluster. Under a strictly lagged prior-exposure definition only 1 of 562 test positives is a novel bidder combination (1,735 of 13,583 test tenders are novel), so novelty-stratum performance cannot be estimated on this snapshot.
- Robustness (Section 6.2): monthly AUC in [0.985, 1.000], AP in [0.83, 1.00]; contamination sweep invariant from 0.005 to 0.30.
- Cross-market validation (Section 6.5, Table 5): frozen Chile models scored on Peru OECE 2016 (25,141 tenders, 271 positives, prevalence 1.08%). Structural-plus-graph AUC 0.478 / AP 0.009; semantic-only AUC 0.575 / AP 0.085; linear fusion AUC 0.587 / AP 0.070; structural-plus-degree AUC 0.577 / AP 0.029. Cluster bootstrap over 17 sanctioned-firm clusters gives semantic-only AP 95% CI [0.038, 0.163] and leave-one-firm-out AP 0.045–0.094; all 12 pharma firms have non-zero recall@500 (0.17–0.75), all 5 print firms are zero. Within-Peru supervised reference (first 70% train, last 30% test, 94 positives) reaches structural-plus-graph AUC 0.926 / AP 0.421 and structural-plus-degree AUC 0.965 / AP 0.462. The result is a concept/decision-boundary transfer failure, not evidence that the features are uninformative in Peru (`p20_peru_transfer.json`, `p22_peru_local_reference.json`).
## Notes on data conventions (added 2026-12-27)

- **Snapshot-year basis (Section 6.4).** The counts 43 / 1,590 / 3,080 / 9,078 / 31,485 for 2021-2025 classify each tender by its procurement-code year, i.e. the two-digit year suffix of the ChileCompra OCID (e.g. `...-LE25` is a 2025 code). They are not tender-period years: by `tender_period_start` the same 45,276 tenders split 2022: 1,577 / 2023: 3,090 / 2024: 9,022 / 2025: 31,587 (no 2021 record), and by `tender_period_end` 1,444 / 3,109 / 8,062 / 32,661. Reproduce with `python code/snapshot_year_distribution.py <processes.csv.gz>`; output in `results/snapshot_year_distribution.json`.
- **Score-file precision.** `results/p20_peru_scores.csv.gz` and `results/p23_scores.csv` store scores rounded to six decimals. Ties at the bottom of the distribution make an AUC recomputed from these CSV files differ slightly from the full-precision AUC in the JSON files (for example Peru struct_degree 0.603 from the CSV vs 0.577 in `p20_peru_transfer.json`, and struct_sem_graph 0.314 vs 0.313). AP, p@k and recall agree; the JSON values are authoritative for AUC.
- **Manuscript sync.** On 2026-12-27 the manuscript title and all section/table pointers in this README were updated to the submission version (8 sections, Tables 1-6, Figs 1-2). Earlier drafts referred to an older title and to Section 5.x / Table 2, 5, 9, 10, 11 numbering, which no longer exists in the submitted files.