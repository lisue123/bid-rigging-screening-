# -*- coding: utf-8 -*-
"""Procurement-code-year distribution of the 2025 ChileCompra snapshot.

The manuscript (Section 6.4) reports that the 45,276-tender snapshot retains
43, 1,590, 3,080, 9,078 and 31,485 records for the procurement-code years
2021-2025.  The year is read from the ChileCompra OCID itself, whose last two
digits encode the year of the procurement code (e.g. ``ocds-70d2nz-...-LE25``
is a 2025 tender).  This is *not* the tender-period start year: by
``tender_period_start`` the same 45,276 tenders split 2022: 1,577 /
2023: 3,090 / 2024: 9,022 / 2025: 31,587.  Both tabulations are written to
the output JSON so either convention can be checked.

Usage:
  python code/snapshot_year_distribution.py <processes.csv.gz> [--out results/snapshot_year_distribution.json]
"""
import argparse
import collections
import csv
import gzip
import json
import re
from pathlib import Path


def open_csv(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")
    return open(path, "r", encoding="utf-8", errors="replace", newline="")


def ocid_year(ocid):
    m = re.search(r"(\d{2})$", ocid or "")
    return ("20" + m.group(1)) if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processes")
    ap.add_argument("--out", default="results/snapshot_year_distribution.json")
    args = ap.parse_args()

    code_year = collections.Counter()
    period_start_year = collections.Counter()
    n = 0
    with open_csv(args.processes) as f:
        for row in csv.DictReader(f):
            n += 1
            code_year[ocid_year(row.get("ocid", ""))] += 1
            period_start_year[(row.get("tender_period_start") or "")[:4]] += 1

    out = {
        "n_tenders": n,
        "procurement_code_year_field": "last two digits of the ChileCompra OCID (e.g. LE25 -> 2025)",
        "procurement_code_year_counts": dict(sorted(code_year.items())),
        "tender_period_start_year_counts": dict(sorted(period_start_year.items())),
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()