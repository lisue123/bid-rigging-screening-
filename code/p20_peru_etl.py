# -*- coding: utf-8 -*-
"""Peru OECE 2016 OCDS ETL for cross-market external validation.

Input : 2016.jsonl.gz from OCP publication 135 (CC BY 4.0)
Output: peru_2016_processes.csv.gz, peru_2016_bids.csv.gz, peru_2016_labels.json
Labels: bidder-name match to firms sanctioned in INDECOPI CLC resolutions
  - Res. 015-2021/CLC (printing cartel, 2009-2016; final decision 2021)
  - Res. 213-2025/CLC (pharma cartel, 2006-2020; first-instance decision Nov 2025)
Every tender is kept; downstream filters n_bidders >= 3 (primary) or >= 2.
"""
import csv
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path(r"D:\豆包工作\电子招投标\跨市场\peru\2016.jsonl.gz")
OUT = Path(r"D:\豆包工作\电子招投标\跨市场\peru")

PRINT_ALIASES = [
    "AMAUTA IMPRESIONES COMERCIALES",
    "EMPRESA EDITORA EL COMERCIO",
    "METROCOLOR",
    "CORPORACION GRAFICA NAVARRETE",
    "QUAD/GRAPHICS PERU",
    "QUAD GRAPHICS PERU",
    "INDUSTRIA GRAFICA CIMAGRAF",
]
PHARMA_ALIASES = [
    "MEDIFARMA",
    "LABORATORIOS AC FARMA",
    "DISTRIBUIDORA DROGUERIA SAGITARIO",
    "INSTITUTO QUIMIOTERAPICO",
    "TEVA PERU",
    "LABORATORIOS PORTUGAL",
    "LABORATORIOS AMERICANOS",
    "BRAUN MEDICAL PERU",
    "LABORATORIOS UNIDOS",
    "PHARMAGEN",
    "OQ PHARMA",
    "LABORATORIOS LANSIER",
    "PEREDA DISTRIBUIDORES",
]
# canonical firm labels used for cluster attribution
def canon_firm(name, aliases, kind):
    n = name.upper()
    if kind == "print":
        rules = [
            ("AMAUTA IMPRESIONES COMERCIALES", "Amauta-ElComercio"),
            ("EMPRESA EDITORA EL COMERCIO", "Amauta-ElComercio"),
            ("METROCOLOR", "Metrocolor"),
            ("CORPORACION GRAFICA NAVARRETE", "Navarrete"),
            ("QUAD/GRAPHICS PERU", "QuadGraphics"),
            ("QUAD GRAPHICS PERU", "QuadGraphics"),
            ("INDUSTRIA GRAFICA CIMAGRAF", "Cimagraf"),
        ]
    else:
        rules = [
            ("MEDIFARMA", "Medifarma"),
            ("LABORATORIOS AC FARMA", "ACFarma"),
            ("DISTRIBUIDORA DROGUERIA SAGITARIO", "Sagitario"),
            ("INSTITUTO QUIMIOTERAPICO", "IQFarma"),
            ("TEVA PERU", "TevaPeru"),
            ("LABORATORIOS PORTUGAL", "Portugal"),
            ("LABORATORIOS AMERICANOS", "Americanos"),
            ("BRAUN MEDICAL PERU", "BBraun"),
            ("LABORATORIOS UNIDOS", "LUSA"),
            ("PHARMAGEN", "Pharmagen"),
            ("OQ PHARMA", "OQPharma"),
            ("LABORATORIOS LANSIER", "Lansier"),
            ("PEREDA DISTRIBUIDORES", "Pereda"),
        ]
    hits = [firm for token, firm in rules if token in n]
    return hits


def norm_ws(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    proc_path = OUT / "peru_2016_processes.csv.gz"
    bid_path = OUT / "peru_2016_bids.csv.gz"
    f_proc = gzip.open(proc_path, "wt", newline="", encoding="utf-8")
    f_bid = gzip.open(bid_path, "wt", newline="", encoding="utf-8")
    wp = csv.DictWriter(f_proc, fieldnames=[
        "ocid", "official_number", "tender_title", "tender_desc",
        "tender_period_start", "tender_period_end", "award_date", "award_value",
        "currency", "buyer_name", "buyer_id", "item_category", "n_bidders",
        "label_print", "label_pharma", "label_union", "matched_firms",
        "case_named", "source_sha256"])
    wb = csv.DictWriter(f_bid, fieldnames=[
        "ocid", "tenderer_name", "tenderer_id", "is_winner",
        "sanction_print", "sanction_pharma"])
    wp.writeheader(); wb.writeheader()

    stats = Counter()
    aliases_hits = Counter()
    firm_tenders = Counter()
    named_hit_numbers = Counter()
    case_numbers = {
        "001-2015-MINEDU/VMGP/UE 120",
        "009-2016-MINEDU/VMGP/UE 120",
    }
    with gzip.open(SRC, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            d = json.loads(line)
            t = d.get("tender") or {}
            ts = t.get("tenderers") or []
            if not ts:
                stats["no_tenderer"] += 1
                continue
            stats["records"] += 1
            ocid = d.get("ocid") or ""
            buyer = d.get("buyer") or {}
            period = t.get("tenderPeriod") or {}
            awards = d.get("awards") or []
            winner_ids = {s.get("id") for a in awards for s in (a.get("suppliers") or []) if s.get("id")}
            award0 = awards[0] if awards else {}
            aval = award0.get("value") or {}
            classification = t.get("classification")
            if isinstance(classification, dict):
                cat = classification.get("id") or ""
            elif isinstance(classification, list) and classification:
                cat = (classification[0] or {}).get("id") or ""
            else:
                cat = ""
            matched_print, matched_pharma = [], []
            for x in ts:
                nm = norm_ws(x.get("name"))
                hp = canon_firm(nm, PRINT_ALIASES, "print")
                hq = canon_firm(nm, PHARMA_ALIASES, "pharma")
                if hp:
                    matched_print.extend(hp)
                    for h in hp:
                        aliases_hits["print:" + h] += 1
                if hq:
                    matched_pharma.extend(hq)
                    for h in hq:
                        aliases_hits["pharma:" + h] += 1
            matched = sorted(set(matched_print) | set(matched_pharma))
            for h in matched:
                firm_tenders[h] += 1
            lp = int(bool(matched_print)); lq = int(bool(matched_pharma)); lu = int(bool(matched))
            official = norm_ws(t.get("officialNumber"))
            is_case_named = int(any(c.replace(" ", "").upper() in official.replace(" ", "").upper()
                                    for c in case_numbers))
            if is_case_named:
                named_hit_numbers[official] += 1
            wp.writerow(dict(
                ocid=ocid, official_number=official,
                tender_title=norm_ws(t.get("title"))[:500],
                tender_desc=norm_ws(t.get("description"))[:3000],
                tender_period_start=period.get("startDate") or "",
                tender_period_end=period.get("endDate") or "",
                award_date=award0.get("date") or "",
                award_value=aval.get("amount") if aval.get("amount") is not None else "",
                currency=aval.get("currency") or "",
                buyer_name=norm_ws(buyer.get("name"))[:250],
                buyer_id=buyer.get("id") or "",
                item_category=cat, n_bidders=len(ts),
                label_print=lp, label_pharma=lq, label_union=lu,
                matched_firms=";".join(matched), case_named=is_case_named,
                source_sha256=hashlib.sha256(line.encode("utf-8")).hexdigest()))
            for i, x in enumerate(ts):
                nm = norm_ws(x.get("name"))
                tid = x.get("id") or ""
                wb.writerow(dict(
                    ocid=ocid, tenderer_name=nm[:250], tenderer_id=tid,
                    is_winner=int(bool(tid and tid in winner_ids)),
                    sanction_print=int(bool(canon_firm(nm, PRINT_ALIASES, "print"))),
                    sanction_pharma=int(bool(canon_firm(nm, PHARMA_ALIASES, "pharma")))))
            stats["bids"] += len(ts)
            stats["n_ge2"] += int(len(ts) >= 2)
            stats["n_ge3"] += int(len(ts) >= 3)
            stats["pos_print_ge3"] += int(bool(lp) and len(ts) >= 3)
            stats["pos_pharma_ge3"] += int(bool(lq) and len(ts) >= 3)
            stats["pos_union_ge3"] += int(bool(lu) and len(ts) >= 3)
            stats["pos_union_all"] += lu
            stats["case_named"] += is_case_named
    f_proc.close(); f_bid.close()
    out = dict(
        statistics=dict(stats), firm_tenders=dict(firm_tenders),
        bidder_alias_hits=dict(aliases_hits),
        case_named_official_numbers=dict(named_hit_numbers),
        sources=dict(
            ocds="https://data.open-contracting.org/en/publication/135",
            print_resolution="Res. 015-2021/CLC-INDECOPI (2021-05-05), Expte. 002-2019/CLC",
            pharma_resolution="Res. 213-2025/CLC-INDECOPI (2025-11-21), Expte. 004-2024/CLC"),
        caveats=[
            "Labels are firm-name matches to sanctioned firms, not tender-level adjudicated collusion findings.",
            "Res. 213-2025/CLC is a first-instance administrative sanction as of 2026-12; appeal status not verified.",
            "Res. 015-2021/CLC sanction covers printing cartel 2009-2016; final text lists sanctions on Amauta-El Comercio, Metrocolor, Navarrete, Quad Graphics and Cimagraf."])
    (OUT / "peru_2016_labels.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())