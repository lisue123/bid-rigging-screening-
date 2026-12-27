# -*- coding: utf-8 -*-
"""P14 label-time-aware retraining for 2022->2023 forward fold.

Drops the 2025 Publictrail report cluster (not available when scoring 2023
tenders) from BOTH 2022 training labels and 2023 test labels, then retrains
the four models with the same protocol via cross_year_exp.run_fold.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, r"D:\豆包工作\电子招投标\预实验\跨年补数")
import cross_year_exp as cxy

OUT = Path(r"D:\豆包工作\电子招投标\仓库\results")


def main():
    p22, b22, w22 = cxy.load_year(2022)
    p23, b23, w23 = cxy.load_year(2023)
    seen = {r["ocid"] for r in p22}
    p23 = [r for r in p23 if r["ocid"] not in seen]
    procs = p22 + p23
    bb = defaultdict(list); ww = defaultdict(set)
    for d, src in ((bb, b22), (bb, b23), (ww, w22), (ww, w23)):
        for k, v in src.items():
            if isinstance(v, set):
                d[k] |= v
            else:
                d[k].extend(v)
    cxy.KEYWORDS = ["CARIBEAN", "HOSPIFARMA", "FLEX PHARMA", "ACONFAR"]
    res = cxy.run_fold("label_time_aware_2022_to_2023_no_publictrail", procs, bb, ww, len(p22))
    OUT.joinpath("p14_label_time_aware.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", flush=True)


if __name__ == "__main__":
    main()