# -*- coding: utf-8 -*-
"""ETL: ChileCompra OCDS jsonl -> 投标级补数模板 (processes.csv / bids.csv / sources.tsv)

用法:
  python etl_chilecompra.py <input.jsonl[.gz]> --outdir <out_dir> [--year 2025] [--max-docs 2000]

输入: OCP publication 144 (ChileCompra, CC0) 的 jsonl.gz 下载文件
输出: 模板 v1.0 规范的 processes.csv, bids.csv, docs_manifest.tsv, etl_stats.json

只提取模板必需字段；不下载投标文档本体(如需, 用 --fetch-docs 阶段二脚本单独执行)。
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

REQUIRED_TENDERER_KEYS = ("id", "name")


def open_maybe_gzip(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, "r", encoding="utf-8", errors="ignore")


def iter_releases(line):
    """OCP jsonl 行可能是 {ocid, records:[...]} 或单 release。"""
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        return
    if isinstance(rec.get("records"), list):
        for r in rec["records"]:
            if isinstance(r, dict):
                yield r
    elif isinstance(rec, dict):
        yield rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max-docs", type=int, default=2000,
                    help="最多保留带>=3投标人项目的数量(种子集大小)")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    stats = dict(lines=0, releases=0, kept_processes=0, kept_bids=0,
                 bid_text_nonnull=0, bid_value_nonnull=0,
                 bidders_ge3=0, buyer_ids=set())

    f_proc = open(out / "processes.csv", "w", newline="", encoding="utf-8")
    f_bid = open(out / "bids.csv", "w", newline="", encoding="utf-8")
    w_proc = csv.DictWriter(f_proc, fieldnames=[
        "ocid", "source", "source_url", "source_sha256", "proc_method",
        "procurement_method_details", "tender_title", "tender_desc",
        "tender_period_start", "tender_period_end", "award_date", "award_value",
        "currency", "buyer_name", "buyer_id", "item_category", "n_bidders",
        "bid_opening_date", "label_sanction", "label_collusion", "label_source",
        "label_date"])
    w_proc.writeheader()
    w_bid = csv.DictWriter(f_bid, fieldnames=[
        "bid_id", "ocid", "tenderer_name", "tenderer_id", "is_winner",
        "bid_value", "currency", "bid_text_version", "submitted_at",
        "sanction_flag_at_award", "performance_outcome", "performance_source"])
    w_bid.writeheader()

    kept = 0
    with open_maybe_gzip(args.input) as f:
        for line in f:
            stats["lines"] += 1
            for rel in iter_releases(line):
                stats["releases"] += 1
                tender = rel.get("tender") or {}
                tenderers = tender.get("tenderers") or []
                if len(tenderers) < 3:
                    continue
                ocid = rel.get("ocid")
                if not ocid:
                    continue
                awards = rel.get("awards") or []
                winner_ids = {s.get("id") for a in awards for s in (a.get("suppliers") or []) if s.get("id")}
                buyer = (rel.get("buyer") or {})
                period = (tender.get("tenderPeriod") or {})
                award0 = awards[0] if awards else {}
                award_value = award0.get("value") or {}
                currency = award_value.get("currency") or ""

                proc = dict(
                    ocid=ocid, source="chilecompra_ocds",
                    source_url="https://data.open-contracting.org/en/publication/144",
                    source_sha256=hashlib.sha256(line.encode("utf-8")).hexdigest(),
                    proc_method=tender.get("procurementMethod") or "",
                    procurement_method_details=tender.get("procurementMethodDetails") or "",
                    tender_title=(tender.get("title") or "")[:300],
                    tender_desc=(tender.get("description") or "")[:2000],
                    tender_period_start=period.get("startDate") or "",
                    tender_period_end=period.get("endDate") or "",
                    award_date=award0.get("date") or "",
                    award_value=award_value.get("amount") if award_value.get("amount") is not None else "",
                    currency=currency,
                    buyer_name=(buyer.get("name") or "")[:200],
                    buyer_id=buyer.get("id") or "",
                    n_bidders=len(tenderers),
                    bid_opening_date="",
                    label_sanction=0, label_collusion=0,
                    label_source="", label_date="")
                classification = tender.get("classification")
                if isinstance(classification, dict):
                    category = classification.get("id") or ""
                elif isinstance(classification, list) and classification:
                    category = (classification[0] or {}).get("id") or ""
                else:
                    category = ""
                proc["item_category"] = category
                w_proc.writerow(proc)
                stats["kept_processes"] += 1
                stats["bidders_ge3"] += 1
                if proc["buyer_id"]:
                    stats["buyer_ids"].add(proc["buyer_id"])

                for i, t in enumerate(tenderers):
                    tid = t.get("id") or ""
                    is_win = 1 if tid and tid in winner_ids else 0
                    bid = dict(
                        bid_id=f"{ocid}#{i}",
                        ocid=ocid,
                        tenderer_name=(t.get("name") or "")[:200],
                        tenderer_id=tid,
                        is_winner=is_win,
                        bid_value="", currency=currency,
                        bid_text_version="",
                        submitted_at="",
                        sanction_flag_at_award=0,
                        performance_outcome="unknown",
                        performance_source="")
                    w_bid.writerow(bid)
                    stats["kept_bids"] += 1

                kept += 1
                if kept >= args.max_docs:
                    break
            if kept >= args.max_docs:
                break

    f_proc.close()
    f_bid.close()
    stats["buyer_ids"] = len(stats["buyer_ids"])
    (out / "etl_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
