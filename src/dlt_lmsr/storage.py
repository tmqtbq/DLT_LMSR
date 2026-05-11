"""CSV 持久化与加载。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from .fetcher import DrawRecord

_HEADER = ["issue", "date", "r1", "r2", "r3", "r4", "r5", "b1", "b2"]


def save_csv(path: str | Path, records: Iterable[DrawRecord]) -> int:
    """保存为标准 CSV,返回写入行数。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_HEADER)
        for rec in records:
            w.writerow([rec.issue, rec.date, *rec.front, *rec.back])
            n += 1
    return n


def load_csv(path: str | Path) -> list[DrawRecord]:
    """加载 CSV 并校验每条记录。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    out: list[DrawRecord] = []
    with p.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rec = DrawRecord(
                issue=row["issue"],
                date=row["date"],
                front=tuple(sorted(int(row[f"r{i}"]) for i in range(1, 6))),
                back=tuple(sorted(int(row[f"b{i}"]) for i in range(1, 3))),
            )
            rec.validate()
            out.append(rec)
    out.sort(key=lambda x: x.issue)
    return out


__all__ = ["save_csv", "load_csv"]
