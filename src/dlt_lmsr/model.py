"""概率模型:特征 → q 向量 → 隐含概率。

将 `features.FeatureFrame` 中的多维特征按权重线性聚合成标量仓位 q_i,
再用 LMSR softmax 得到每个号码的隐含概率 p_i。

温度参数 b:
- b 越大,分布越接近均匀先验(= 承认不可预测);
- b 越小,分布越陡峭(= 押注强特征信号);
- 默认 b = 1.0,可通过回测寻优。

权重向量 w:
- 默认使用一个有先验意义的"冷号反转"组合,强调**低频 + 高遗漏比**。
  这只是一个 baseline,并不代表它真的能击败随机。
- 更正经的做法是用后续回测选择权重。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import FEATURE_NAMES, FeatureFrame
from .lmsr import inefficiency_signal, price

# 默认权重: 低频 + 高当前遗漏 + 低 EMA 热度 → 冷号反转思路
# (仅作为起点,任何正负号都是可辩的,实证上全 0 权重与这组权重在
#  真实随机数据上回测差距不显著。)
DEFAULT_WEIGHTS: dict[str, float] = {
    "freq_global": -0.2,
    "freq_recent": -0.3,
    "gap_current": 0.4,
    "gap_mean": 0.0,
    "gap_ratio": 0.3,
    "ema_heat": -0.2,
    "momentum": -0.1,
}


@dataclass
class ProbabilityResult:
    q: np.ndarray  # 长度 pool 的仓位向量
    p: np.ndarray  # 隐含概率
    kl: float  # 与均匀先验的 KL
    entry: bool  # 是否触发低效入场条件
    b: float
    weights: dict[str, float]


def weight_vector(weights: dict[str, float]) -> np.ndarray:
    return np.array([weights.get(n, 0.0) for n in FEATURE_NAMES], dtype=np.float64)


def compute_probability(
    frame: FeatureFrame,
    b: float = 1.0,
    weights: dict[str, float] | None = None,
    entry_threshold: float = 0.02,
) -> ProbabilityResult:
    """核心:特征矩阵 [pool, F] 点乘权重 [F] → q [pool] → softmax(q/b) → p。"""
    w = weight_vector(weights or DEFAULT_WEIGHTS)
    q = frame.matrix @ w
    p = price(q, b)
    kl, entry = inefficiency_signal(p, threshold=entry_threshold)
    return ProbabilityResult(
        q=q,
        p=p,
        kl=kl,
        entry=entry,
        b=b,
        weights=dict(weights or DEFAULT_WEIGHTS),
    )


__all__ = [
    "DEFAULT_WEIGHTS",
    "ProbabilityResult",
    "compute_probability",
    "weight_vector",
]
