"""号码组合推荐器。

三种策略:
  - ``topk``         : 直接取 softmax 概率前 K 个号码
  - ``sample``       : 依据 p 向量做加权无放回采样,天然带随机性
  - ``inefficiency`` : 仅当 KL 低效信号大于阈值时才按 topk 出票,
                       否则回退到均匀采样(表示"当前无信号,不建议下注")

同时生成 N 注独立推荐,便于用户做多注组合。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from . import BACK_PICK, FRONT_PICK
from .features import build_features
from .fetcher import DrawRecord
from .model import DEFAULT_WEIGHTS, compute_probability


@dataclass
class Ticket:
    front: tuple[int, ...]
    back: tuple[int, ...]
    score: float  # 该注的总概率得分 ∏ p_i (对数域求和)

    def __str__(self) -> str:
        f = " ".join(f"{x:02d}" for x in self.front)
        b = " ".join(f"{x:02d}" for x in self.back)
        return f"前区 [{f}]  后区 [{b}]  score={self.score:+.4f}"


def _topk(p: np.ndarray, k: int) -> tuple[int, ...]:
    idx = np.argsort(-p)[:k]
    return tuple(sorted(int(i) + 1 for i in idx))


def _topk_variant(p: np.ndarray, k: int, variant: int) -> tuple[int, ...]:
    """返回一个"扰动 topk"组合。

    variant=0 等价于纯 topk;variant>=1 时,把第 (k - 1 - ((variant-1) % k)) 名号码
    替换为第 k + ((variant-1) // k) 名,保证每注互不相同。
    """
    if variant <= 0:
        return _topk(p, k)
    order = np.argsort(-p)
    picks = list(order[:k])
    replace_pos = (k - 1) - ((variant - 1) % k)
    replace_with_rank = k + ((variant - 1) // k)
    if replace_with_rank >= len(order):
        replace_with_rank = len(order) - 1
    picks[replace_pos] = order[replace_with_rank]
    return tuple(sorted(int(i) + 1 for i in picks))


def _sample(p: np.ndarray, k: int, rng: random.Random) -> tuple[int, ...]:
    # 无放回加权采样
    pool = list(range(len(p)))
    probs = p.copy()
    picks: list[int] = []
    for _ in range(k):
        probs_sum = probs.sum()
        if probs_sum <= 0:
            # 全部被拿走或概率全 0,退化为均匀
            remaining = [i for i in pool if i not in picks]
            x = rng.choice(remaining)
        else:
            r = rng.random() * probs_sum
            acc = 0.0
            x = pool[-1]
            for i, prob in enumerate(probs):
                if i in picks:
                    continue
                acc += prob
                if acc >= r:
                    x = i
                    break
        picks.append(x)
        probs[x] = 0.0
    return tuple(sorted(i + 1 for i in picks))


def _score(p: np.ndarray, nums: tuple[int, ...]) -> float:
    eps = 1e-12
    return float(np.sum(np.log(np.clip(p[[n - 1 for n in nums]], eps, 1.0))))


def recommend(
    history: list[DrawRecord],
    n_tickets: int = 5,
    strategy: str = "topk",
    b: float = 1.0,
    weights: dict[str, float] | None = None,
    entry_threshold: float = 0.02,
    seed: int | None = None,
) -> tuple[list[Ticket], dict]:
    """生成 n_tickets 注推荐。

    返回 (tickets, meta),meta 包含前/后区 KL、入场标记等诊断信息。
    """
    if strategy not in {"topk", "sample", "inefficiency"}:
        raise ValueError(f"unknown strategy: {strategy}")
    if len(history) < 50:
        raise ValueError("历史样本过少,至少需要 50 期")

    front_frame = build_features(history, is_front=True)
    back_frame = build_features(history, is_front=False)
    front = compute_probability(
        front_frame, b=b, weights=weights or DEFAULT_WEIGHTS, entry_threshold=entry_threshold
    )
    back = compute_probability(
        back_frame, b=b, weights=weights or DEFAULT_WEIGHTS, entry_threshold=entry_threshold
    )

    rng = random.Random(seed)
    # 对于 inefficiency 策略:没信号就退回均匀分布
    front_p = front.p
    back_p = back.p
    if strategy == "inefficiency":
        if not front.entry:
            front_p = np.full_like(front_p, 1.0 / len(front_p))
        if not back.entry:
            back_p = np.full_like(back_p, 1.0 / len(back_p))

    tickets: list[Ticket] = []
    for i in range(n_tickets):
        if strategy == "topk":
            fn = _topk_variant(front_p, FRONT_PICK, variant=i)
            # 后区变种步长小一点,避免全部重复
            bn = _topk_variant(back_p, BACK_PICK, variant=i // 2)
        else:
            fn = _sample(front_p, FRONT_PICK, rng)
            bn = _sample(back_p, BACK_PICK, rng)
        s = _score(front.p, fn) + _score(back.p, bn)
        tickets.append(Ticket(front=fn, back=bn, score=s))

    meta = {
        "strategy": strategy,
        "b": b,
        "front_kl": front.kl,
        "back_kl": back.kl,
        "front_entry": front.entry,
        "back_entry": back.entry,
        "front_top5_p": [float(p) for p in sorted(front.p, reverse=True)[:5]],
        "back_top3_p": [float(p) for p in sorted(back.p, reverse=True)[:3]],
    }
    return tickets, meta


__all__ = ["Ticket", "recommend"]
