# -*- coding: utf-8 -*-
"""人工核对代理审计 (M2 标签匹配抽样核对 + M3 named-tender 全量核对)
M2: 从 labels_update.csv 分层抽样 100 条 (matched 80 / needs_review 20),
    在对应制裁报告 PDF 全文中核对投标企业名是否真实出现, 逐条判定。
M3: 对 5 份报告 PDF 全量提取 OC 码候选 (原 regex + 宽松 regex + 上下文),
    逐条人工判定是否为真实采购码, 并对真实码做快照内的存在性/近邻复核。
输出: audit_results.json + 逐条明细 csv。
"""
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from pypdf import PdfReader

BASE = Path(r"D:\豆包工作\电子招投标\预实验\补数")
OUT = BASE / "labels_out"
RNG_SEED = 42

# ---------- 文本规范化 ----------
def norm_text(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).upper().strip()

# ---------- 加载报告全文 ----------
pdf_texts = {}
for pdf in (BASE / "sanctions_sources").glob("*.pdf"):
    t = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(pdf)).pages)
    pdf_texts[pdf.name] = t
    print(f"[pdf] {pdf.name}: {len(t)} chars")

# 报告编号 -> 本地文件 (文件名内嵌编号 / PUBLICTRAIL 对应 1358)
def source_to_pdf(src_url):
    m = re.search(r"(\d{3,4})[-.]?", Path(src_url).stem + "-")
    num = re.search(r"/(\d{3,4})\.pdf$", src_url)
    if num:
        n = num.group(1)
    else:
        n = "1358"  # 1358-INFORME-PUBLICTRAIL-...
    for name in pdf_texts:
        if re.search(rf"\b{n}\b", name) or (n == "1358" and "PUBLICTRAIL" in name):
            return name
    return None

pdf_by_num = {}
for pdf_name in pdf_texts:
    m = re.match(r"\d{4}_(\d{3,4})_", pdf_name)
    if m:
        pdf_by_num[m.group(1)] = pdf_name
    if "PUBLICTRAIL" in pdf_name:
        pdf_by_num["1358"] = pdf_name
print("pdf_by_num:", pdf_by_num)

# ---------- M2: 匹配抽样核对 ----------
rows = list(csv.DictReader(open(OUT / "labels_update.csv", encoding="utf-8-sig")))

def firm_parts(name):
    parts = [p.strip() for p in name.split("|") if p.strip()]
    return parts

# 去掉法律后缀的"核心词"用于宽松核对
SUFFIX = ["LTDA", "SPA", "S.A.", "SA", "LIMITADA", "CIA", "COMPANIA", "INVESTMENT", "PHARMA"]
def core_tokens(name):
    toks = re.split(r"[\s,.]+", norm_text(name))
    return [t for t in toks if t and t not in {"LTDA", "SPA", "SA", "LIMITADA", "S.A."}]

def check_in_report(row, full_text):
    T = norm_text(full_text)
    parts = firm_parts(row["tenderer_name"])
    legal = norm_text(parts[0]) if parts else ""
    commercial = norm_text(parts[-1]) if len(parts) > 1 else ""
    verdict, evidence = "not_found", ""
    if legal and len(legal) >= 8 and legal in T:
        verdict, evidence = "confirmed_legal_exact", legal
    elif commercial and len(commercial) >= 8 and commercial in T:
        verdict, evidence = "confirmed_commercial_exact", commercial
    else:
        # 宽松: 核心词组全部出现 (同段落 200 字符窗口)
        toks = core_tokens(row["tenderer_name"])
        toks = [t for t in toks if t not in {"LTDA", "SPA", "SA", "LIMITADA"}]
        if toks:
            # 全文搜索首两个最长核心词共现
            key = sorted(toks, key=len, reverse=True)[:2]
            for m in re.finditer(re.escape(key[0]), T):
                window = T[max(0, m.start() - 150): m.start() + 250]
                if all(k in window for k in key):
                    verdict, evidence = "confirmed_core_tokens", " ".join(key)
                    break
                # RUT 交叉: 公司核心词后跟 RUT 格式也算确认
        if verdict == "not_found" and toks:
            # 单一最长核心词出现次数 (可能改名/缩写)
            k = sorted(toks, key=len, reverse=True)[0]
            if len(k) >= 6 and T.count(k) >= 1:
                verdict, evidence = "partial_token_found", k
    return verdict, evidence

import random
rnd = random.Random(RNG_SEED)
matched_rows = [r for r in rows if r["flag"] == "matched"]
review_rows = [r for r in rows if r["flag"] == "needs_review"]
sample = rnd.sample(matched_rows, 80) + rnd.sample(review_rows, 20)

audit_rows = []
by_report = defaultdict(list)
for r in sample:
    pdf_name = pdf_by_num.get(re.search(r"/(\d{3,4})\.pdf$", r["label_source"]).group(1)
                              if re.search(r"/(\d{3,4})\.pdf$", r["label_source"]) else "1358")
    by_report[pdf_name].append(r)

for pdf_name, rs in by_report.items():
    full = pdf_texts[pdf_name]
    for r in rs:
        verdict, ev = check_in_report(r, full)
        audit_rows.append({**{k: r[k] for k in ("ocid", "bid_id", "tenderer_name",
                                                "flag", "match_type")},
                           "report": pdf_name, "verdict": verdict, "evidence": ev})

cnt = Counter((a["flag"], a["verdict"]) for a in audit_rows)
print("M2 verdicts:", dict(cnt))
m2 = dict(
    n_sampled=len(audit_rows),
    matched_80=dict(Counter(a["verdict"] for a in audit_rows if a["flag"] == "matched")),
    needs_review_20=dict(Counter(a["verdict"] for a in audit_rows if a["flag"] == "needs_review")),
)
with open(OUT / "audit_m2_detail.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
    w.writeheader(); w.writerows(audit_rows)

# ---------- M3: named-tender 全量核对 ----------
oc_pat = re.compile(r"\b(\d{2,6}-\d{1,4}[-\s]*[A-Z]{1,4}\s?\d{2,4})\b")
oc_pat_loose = re.compile(r"\b(\d{2,6}\s?-\s?\d{1,4}\s?[-–]\s?[A-Za-z]{1,5}\s?\d{0,4})\b")
m3_rows = []
seen = set()
for pdf_name, full in pdf_texts.items():
    T = norm_text(full)
    for m in oc_pat.finditer(T):
        code = re.sub(r"\s+", "", m.group(1).upper())
        if code in seen:
            continue
        seen.add(code)
        ctx = T[max(0, m.start() - 120): m.end() + 80]
        m3_rows.append(dict(report=pdf_name, code=code, context=ctx,
                            regex="strict"))
    for m in oc_pat_loose.finditer(T):
        code = re.sub(r"\s+", "", m.group(1).upper())
        if code in seen:
            continue
        seen.add(code)
        ctx = T[max(0, m.start() - 120): m.end() + 80]
        m3_rows.append(dict(report=pdf_name, code=code, context=ctx, regex="loose"))
print("M3 candidates:", len(m3_rows))

# 快照内存在性 + org 覆盖复核
procs = list(csv.DictReader(open_csv := __import__("gzip").open(
    str(BASE / "全量2025_chilecompra" / "processes.csv.gz"), "rt", encoding="utf-8", errors="ignore")))
ocids = [p["ocid"] for p in procs]
ocid_set = set(ocids)
org_in_snapshot = Counter(o.split("-")[2] for o in ocids)

def ocdi_pat(code):
    m = re.match(r"^(\d{2,6})-(\d{1,4})[-\s]*([A-Z]{1,4})(\d{2,4})$", code)
    if not m:
        return None
    org, item, typ, yy = m.groups()
    return f"ocds-70d2nz-{org}-{item}-{typ}{yy}", org

for r in m3_rows:
    r["judgement"] = ""   # 人工判定占位: genuine_code / not_a_code / partial
for r in m3_rows:
    p = ocdi_pat(r["code"])
    r["ocid_pat"] = p[0] if p else ""
    r["org"] = p[1] if p else ""
    r["org_in_snapshot"] = (p[1] in org_in_snapshot) if p else None
    r["exact_in_snapshot"] = (p[0] in ocid_set) if p else None

with open(OUT / "audit_m3_detail.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(m3_rows[0].keys()))
    w.writeheader(); w.writerows(m3_rows)

res = dict(M2=m2, M3=dict(n_candidates=len(m3_rows),
                          n_strict=len([r for r in m3_rows if r["regex"] == "strict"]),
                          n_loose_extra=len([r for r in m3_rows if r["regex"] == "loose"])))
(OUT / "audit_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
print(json.dumps(res, indent=2))
