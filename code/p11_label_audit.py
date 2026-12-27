# -*- coding: utf-8 -*-
"""P11 label audit: random matched / needs-review samples + random-bid screen.

Uses the five Observatorio ChileCompra report texts and labels_update.csv.
Reports exact/partial agreement and Wilson intervals; compares with the
previous 100-row audit detail file.
"""
import csv
import gzip
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\豆包工作\电子招投标")
LAB = ROOT / "仓库" / "labels_out" / "labels_update.csv"
AUD = ROOT / "仓库" / "labels_out" / "audit_m2_detail.csv"
REP = ROOT / "预实验" / "跨年补数" / "sanctions_txt"
BIDS = ROOT / "预实验" / "补数" / "全量2025_chilecompra" / "bids.csv.gz"
OUT = ROOT / "仓库" / "results"
OUT.mkdir(exist_ok=True)
KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR", "PUBLICTRAIL"]
GENERIC = {"LTDA", "LIMITADA", "SPA", "SA", "CHILE", "SOCIEDAD", "ANONIMA", "E", "DE", "DEL", "LA", "Y", "INVESTMENT", "SERVICIOS", "INGENIERIA", "LABORATORIO", "FARMACEUTICA", "COMERCIAL", "EMPRESA"}


def norm(s):
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def check_name(tenderer, rep_norm, rep_tokens):
    sides = [x for x in (tenderer or "").split("|") if x.strip()]
    pats = [norm(x) for x in sides] or [norm(tenderer)]
    exact = False
    exact_side = []
    for p in pats:
        if p and f" {p} " in f" {rep_norm} ":
            exact = True
            exact_side.append(p)
    toks = set()
    for p in pats:
        toks |= {t for t in p.split() if len(t) >= 4 and t not in GENERIC}
    hit = sorted(t for t in toks if t in rep_tokens)
    frac = (len(hit) / len(toks)) if toks else 0.0
    return dict(exact=exact, exact_side=exact_side, partial=bool(hit), overlap_frac=round(frac, 3), tokens=sorted(toks))


def main():
    reps = []
    for p in sorted(REP.glob("*.txt")):
        reps.append((p.name, norm(p.read_text(encoding="utf-8", errors="ignore"))))
    rep_all = " || ".join(x[1] for x in reps)
    rep_tokens = set(rep_all.split())
    print("reports", len(reps), "tokens", len(rep_tokens), flush=True)

    rows = list(csv.DictReader(open(LAB, encoding="utf-8")))
    for r in rows:
        c = check_name(r["tenderer_name"], rep_all, rep_tokens)
        r.update(exact=c["exact"], exact_side="|".join(c["exact_side"]), partial=c["partial"],
                 overlap_frac=c["overlap_frac"])

    R = dict(
        n_candidates=len(rows),
        candidate_flags=dict(Counter(r["flag"] for r in rows)),
        all_matched=dict(n=sum(1 for r in rows if r["flag"] == "matched"),
                         exact=sum(1 for r in rows if r["flag"] == "matched" and r["exact"]),
                         partial=sum(1 for r in rows if r["flag"] == "matched" and r["partial"])),
        all_needs_review=dict(n=sum(1 for r in rows if r["flag"] == "needs_review"),
                              exact=sum(1 for r in rows if r["flag"] == "needs_review" and r["exact"]),
                              partial=sum(1 for r in rows if r["flag"] == "needs_review" and r["partial"])),
    )

    # random samples with fixed seed
    import random
    rnd = random.Random(20261222)
    matched = [r for r in rows if r["flag"] == "matched"]
    review = [r for r in rows if r["flag"] == "needs_review"]
    sm = rnd.sample(matched, min(100, len(matched)))
    sr = rnd.sample(review, min(100, len(review)))
    R["random_sample_matched_100"] = dict(
        n=len(sm), exact=sum(1 for r in sm if r["exact"]),
        ppv=round(sum(1 for r in sm if r["exact"]) / len(sm), 4) if sm else None,
        wilson95=wilson(sum(1 for r in sm if r["exact"]), len(sm)),
        partial=sum(1 for r in sm if r["partial"] and not r["exact"]),
        by_type=dict(Counter(r["match_type"] for r in sm)))
    R["random_sample_needs_review_100"] = dict(
        n=len(sr), exact=sum(1 for r in sr if r["exact"]),
        exact_rate=round(sum(1 for r in sr if r["exact"]) / len(sr), 4) if sr else None,
        wilson95=wilson(sum(1 for r in sr if r["exact"]), len(sr)),
        partial=sum(1 for r in sr if r["partial"] and not r["exact"]),
        not_found=sum(1 for r in sr if not r["partial"]))

    # compare with previous audit_m2_detail
    old = list(csv.DictReader(open(AUD, encoding="utf-8"))) if AUD.exists() else []
    agree = 0
    for r in old:
        c = check_name(r["tenderer_name"], rep_all, rep_tokens)
        v = r.get("verdict", "")
        pred_conf = c["exact"]
        if (v.startswith("confirmed") and pred_conf) or (v == "not_found" and not c["partial"]) or \
           (v == "partial_token_found" and c["partial"] and not c["exact"]):
            agree += 1
    R["legacy_audit_agreement"] = dict(n=len(old), agree=agree,
                                       agreement=round(agree / len(old), 4) if old else None)

    # random-bid screen for report-named names missed by keyword rule
    bidnames = []
    with gzip.open(BIDS, "rt", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            bidnames.append(r["tenderer_name"])
    rnd2 = random.Random(20261223)
    sbid = rnd2.sample(bidnames, min(2000, len(bidnames)))
    ex = 0; ex_nonkw = 0; kw = 0
    nonkw_examples = []
    for nm in sbid:
        u = (nm or "").upper()
        iskw = any(k in u for k in KEYWORDS)
        if iskw:
            kw += 1
        c = check_name(nm, rep_all, rep_tokens)
        if c["exact"]:
            ex += 1
            if not iskw:
                ex_nonkw += 1
                if len(nonkw_examples) < 10:
                    nonkw_examples.append(nm)
    R["random_bid_screen_2000"] = dict(
        n=len(sbid), keyword_positive=kw, exact_report_match=ex,
        exact_report_match_nonkeyword=ex_nonkw,
        missed_rate=round(ex_nonkw / len(sbid), 5),
        missed_rate_wilson95=wilson(ex_nonkw, len(sbid)),
        nonkeyword_examples=nonkw_examples)

    with open(OUT / "p11_label_audit_samples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ocid", "bid_id", "tenderer_name", "match_type", "flag",
                                          "report", "verdict", "evidence", "exact", "partial", "overlap_frac"])
        w.writeheader()
        for r in sm + sr + old:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    (OUT / "p11_label_audit.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()