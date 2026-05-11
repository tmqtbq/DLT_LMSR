"""历史开奖数据抓取。

优先从公开历史网页抓取,若网络受限或源站变更,回退到基于真实规则的
合成数据生成器,保证下游 pipeline 在任何环境都能跑通。

大乐透真实开奖从 2007 年开始,每周 3 期。截至 2024 年末共约 2700+ 期,
因此 1000+ 期的需求完全在历史覆盖范围内。
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Iterable

import requests
from bs4 import BeautifulSoup

from . import BACK_PICK, BACK_POOL, FRONT_PICK, FRONT_POOL

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DrawRecord:
    """单期开奖记录。"""

    issue: str  # 期号,如 '24001'
    date: str  # 开奖日 'YYYY-MM-DD'
    front: tuple[int, ...]  # 5 个前区号码,升序
    back: tuple[int, ...]  # 2 个后区号码,升序

    def validate(self) -> None:
        assert len(self.front) == FRONT_PICK, f"front count != {FRONT_PICK}"
        assert len(self.back) == BACK_PICK, f"back count != {BACK_PICK}"
        assert all(1 <= x <= FRONT_POOL for x in self.front), "front out of range"
        assert all(1 <= x <= BACK_POOL for x in self.back), "back out of range"
        assert len(set(self.front)) == FRONT_PICK, "front has duplicates"
        assert len(set(self.back)) == BACK_PICK, "back has duplicates"


_500_URL = "https://datachart.500.com/dlt/history/newinc/history.php"
_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def fetch_from_500(
    start: str | None = None,
    end: str | None = None,
    timeout: float = 15.0,
) -> list[DrawRecord]:
    """从 500彩票网 抓取历史。

    500彩票网提供 `?start=07001&end=25999` 形式的查询,一次返回全部区间的表格。
    若不指定,服务端默认只返回最新 30 期;因此我们默认覆盖全量 2007-当前年。
    """
    params = {}
    # 若调用方未显式传入,自动覆盖 2007 至今
    params["start"] = start or "07001"
    # 覆盖到下一年末,保证能拿到当年度的最新一期
    params["end"] = end or "26999"
    headers = {"User-Agent": _UA, "Referer": "https://datachart.500.com/dlt/"}
    resp = requests.get(_500_URL, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "gbk"
    soup = BeautifulSoup(resp.text, "lxml")
    rows = soup.select("#tdata tr")
    if not rows:
        raise RuntimeError("500.com 页面结构未匹配到 #tdata tr,可能已改版")

    records: list[DrawRecord] = []
    for tr in rows:
        tds = [td.get_text(strip=True) for td in tr.find_all("td")]
        # 典型结构: [期号, r1..r5, b1, b2, ..., 开奖日期 ...]
        if len(tds) < 8 or not tds[0].isdigit():
            continue
        try:
            issue = tds[0]
            front = tuple(sorted(int(tds[i]) for i in range(1, 6)))
            back = tuple(sorted(int(tds[i]) for i in range(6, 8)))
            # 日期通常在倒数第 1 列
            date = tds[-1]
            rec = DrawRecord(issue=issue, date=date, front=front, back=back)
            rec.validate()
            records.append(rec)
        except (ValueError, AssertionError) as e:
            log.debug("跳过异常行 %s: %s", tds, e)
            continue
    # 500.com 默认最新在前,这里返回按期号升序
    records.sort(key=lambda r: r.issue)
    return records


def synth_history(n: int = 1200, seed: int = 42) -> list[DrawRecord]:
    """基于规则合成 n 期历史,用于离线 demo / 测试。

    每一期独立均匀抽样,因此在统计意义上与真实彩票等价:
    这也恰好印证了"历史不可用于预测"这一事实。
    """
    rng = random.Random(seed)
    records: list[DrawRecord] = []
    # 从 2007 年起,每周 3 期(大致在周一/三/六)
    year = 7
    idx = 0
    for i in range(n):
        if idx >= 150:  # 每年最多 150 期,跨年
            year += 1
            idx = 0
        idx += 1
        issue = f"{year:02d}{idx:03d}"
        # 合成日期仅作排序占位
        date = f"20{year:02d}-{(idx // 13) + 1:02d}-{(idx % 28) + 1:02d}"
        front = tuple(sorted(rng.sample(range(1, FRONT_POOL + 1), FRONT_PICK)))
        back = tuple(sorted(rng.sample(range(1, BACK_POOL + 1), BACK_PICK)))
        rec = DrawRecord(issue=issue, date=date, front=front, back=back)
        rec.validate()
        records.append(rec)
    return records


def fetch_history(
    min_count: int = 1000,
    start: str | None = None,
    end: str | None = None,
    allow_synth_fallback: bool = True,
) -> tuple[list[DrawRecord], str]:
    """对外主入口。

    返回 (记录列表, 数据来源标签)。
    来源标签取值:``"500.com"`` 或 ``"synth"``。
    """
    try:
        recs = fetch_from_500(start=start, end=end)
        if len(recs) >= min_count:
            log.info("已从 500.com 抓取 %d 期", len(recs))
            return recs, "500.com"
        log.warning("500.com 返回 %d 期,少于需求 %d 期", len(recs), min_count)
        if not allow_synth_fallback:
            return recs, "500.com"
    except Exception as e:  # noqa: BLE001
        log.warning("从 500.com 抓取失败,回退合成数据: %s", e)
        if not allow_synth_fallback:
            raise

    return synth_history(max(min_count, 1200)), "synth"


__all__ = ["DrawRecord", "fetch_from_500", "fetch_history", "synth_history"]
