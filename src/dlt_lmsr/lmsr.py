"""LMSR 核心数学模块。

公式对应图中论文:

    C(q)      = b * ln( Σ_i exp(q_i / b) )          -- 成本函数
    p_i(q)    = exp(q_i / b) / Σ_j exp(q_j / b)     -- 价格 / softmax
    Cost(Δ)   = C(q + Δ e_i) - C(q)                 -- 一笔交易成本
    L_max     = b * ln(n)                           -- 庄家最大损失
    I(p || u) = ln(n) + Σ_i p_i * ln(p_i)            -- KL 散度 (vs 均匀先验)

全部实现为 **数值稳定** 的 numpy 向量化形式,并在极值处使用 log-sum-exp。
"""

from __future__ import annotations

import numpy as np


def logsumexp(x: np.ndarray) -> float:
    """数值稳定的 log Σ exp。"""
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def cost(q: np.ndarray, b: float) -> float:
    """LMSR 成本函数 C(q) = b * ln(Σ exp(q_i / b))。"""
    if b <= 0:
        raise ValueError("b 必须 > 0")
    return b * logsumexp(q / b)


def price(q: np.ndarray, b: float) -> np.ndarray:
    """隐含价格/概率 softmax(q/b),满足 Σ p_i = 1。"""
    if b <= 0:
        raise ValueError("b 必须 > 0")
    z = q / b
    m = np.max(z)
    e = np.exp(z - m)
    return e / e.sum()


def trade_cost(q: np.ndarray, i: int, delta: float, b: float) -> float:
    """把结果 i 的仓位从 q_i 移动到 q_i + delta 所需的成本。"""
    q2 = q.copy()
    q2[i] += delta
    return cost(q2, b) - cost(q, b)


def max_loss(n: int, b: float) -> float:
    """庄家在 n 个互斥结果上的最大损失 L_max = b * ln(n)。"""
    return b * float(np.log(n))


def kl_uniform(p: np.ndarray) -> float:
    """概率向量 p 与均匀分布的 KL 散度,即"低效信号"强度。

    = ln(n) + Σ p_i ln p_i   (约定 0 ln 0 = 0)
    """
    n = len(p)
    safe = np.where(p > 0, p, 1.0)
    return float(np.log(n) + np.sum(p * np.log(safe)) - 0.0 * np.sum(np.where(p > 0, 0, 1)))


def inefficiency_signal(p: np.ndarray, threshold: float = 0.05) -> tuple[float, bool]:
    """返回 (KL 值, 是否超过进场阈值)。

    论文图里将 "Inefficiency Signal — Entry Condition" 作为入场触发,
    我们取默认阈值 0.05 nat(可调),KL 超过它意味着分布显著偏离均匀,
    对应"隐含概率对部分号码已定价偏离公允"。
    """
    k = kl_uniform(p)
    return k, k >= threshold


__all__ = [
    "cost",
    "price",
    "trade_cost",
    "max_loss",
    "kl_uniform",
    "inefficiency_signal",
    "logsumexp",
]
