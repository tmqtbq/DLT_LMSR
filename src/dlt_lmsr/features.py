"""号码特征工程。

把每个号码视为"预测市场的一个结果 i",给它构造若干特征,
这些特征将在 `model.py` 中被加权聚合为 LMSR 仓位向量 q。

输出的特征矩阵对前区 35 维、后区 12 维分别计算。
每列特征统一标准化到 z-score(近似 N(0,1)),以便之后线性组合。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import BACK_POOL, FRONT_POOL
from .fetcher import DrawRecord


# 特征列顺序需要稳定,便于权重向量与列一一对应。
FEATURE_NAMES = (
    "freq_global",  # 全局出现频率 z-score
    "freq_recent",  # 近 N 期出现频率
    "gap_current",  # 距离上次出现的期数 (遗漏值)
    "gap_mean",  # 历史平均间隔
    "gap_ratio",  # 当前遗漏 / 平均间隔
    "ema_heat",  # 指数加权最近热度
    "momentum",  # 近期频率 - 远期频率
)
N_FEATURES = len(FEATURE_NAMES)


def _as_matrix(history: list[DrawRecord], is_front: bool) -> np.ndarray:
    """把历史开奖转成 [T, pool] 的 0/1 指示矩阵。"""
    pool = FRONT_POOL if is_front else BACK_POOL
    T = len(history)
    M = np.zeros((T, pool), dtype=np.int8)
    for t, rec in enumerate(history):
        nums = rec.front if is_front else rec.back
        for x in nums:
            M[t, x - 1] = 1
    return M


def _zscore(x: np.ndarray) -> np.ndarray:
    mu = x.mean()
    sd = x.std()
    if sd < 1e-12:
        return np.zeros_like(x)
    return (x - mu) / sd


def _gap_features(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算 (当前遗漏, 平均间隔)。"""
    T, P = M.shape
    cur_gap = np.zeros(P, dtype=np.float64)
    mean_gap = np.zeros(P, dtype=np.float64)
    for i in range(P):
        col = M[:, i]
        hits = np.flatnonzero(col)
        if len(hits) == 0:
            cur_gap[i] = T
            mean_gap[i] = T
            continue
        # 当前遗漏 = 从最后一次命中到 T-1 的距离
        cur_gap[i] = (T - 1) - hits[-1]
        if len(hits) >= 2:
            mean_gap[i] = float(np.mean(np.diff(hits)))
        else:
            mean_gap[i] = T / max(len(hits), 1)
    return cur_gap, mean_gap


def _ema_heat(M: np.ndarray, half_life: float = 60.0) -> np.ndarray:
    """以 half_life 期为半衰期的指数加权命中率。"""
    T, P = M.shape
    alpha = 1.0 - 0.5 ** (1.0 / half_life)
    heat = np.zeros(P, dtype=np.float64)
    for t in range(T):
        heat = (1 - alpha) * heat + alpha * M[t]
    return heat


@dataclass
class FeatureFrame:
    names: tuple[str, ...]
    # shape [pool, N_FEATURES]
    matrix: np.ndarray
    pool: int

    def get(self, feature: str) -> np.ndarray:
        return self.matrix[:, self.names.index(feature)]


def build_features(
    history: list[DrawRecord],
    is_front: bool,
    recent_window: int = 30,
    far_window: int = 300,
) -> FeatureFrame:
    """构造特征矩阵。

    Parameters
    ----------
    history : 按期号升序的历史开奖列表
    is_front : True 为前区,False 为后区
    recent_window : 近期频率窗口
    far_window : 动量特征的远期窗口
    """
    if not history:
        raise ValueError("history 为空")
    M = _as_matrix(history, is_front)
    T, P = M.shape

    # 1) 全局频率
    freq_global = M.mean(axis=0)

    # 2) 近期频率
    rw = min(recent_window, T)
    freq_recent = M[-rw:].mean(axis=0)

    # 3/4/5) 遗漏相关
    cur_gap, mean_gap = _gap_features(M)
    gap_ratio = cur_gap / np.maximum(mean_gap, 1e-6)

    # 6) EMA 热度
    ema = _ema_heat(M)

    # 7) 动量 = 近期频率 - 远期基线
    fw = min(far_window, T)
    far_freq = M[-fw:].mean(axis=0)
    momentum = freq_recent - far_freq

    cols = [
        _zscore(freq_global),
        _zscore(freq_recent),
        _zscore(cur_gap),
        _zscore(mean_gap),
        _zscore(gap_ratio),
        _zscore(ema),
        _zscore(momentum),
    ]
    mat = np.stack(cols, axis=1)
    assert mat.shape == (P, N_FEATURES)
    return FeatureFrame(names=FEATURE_NAMES, matrix=mat, pool=P)


def parity_large_zone_stats(history: list[DrawRecord]) -> dict:
    """前区开出号码的奇偶、大小、区间(1-12/13-23/24-35)宏观分布统计。"""
    odd_counts = []
    large_counts = []  # >=18 视为大
    zones = []  # 三区 hit 数
    for rec in history:
        odd = sum(1 for x in rec.front if x % 2 == 1)
        large = sum(1 for x in rec.front if x >= 18)
        z1 = sum(1 for x in rec.front if 1 <= x <= 12)
        z2 = sum(1 for x in rec.front if 13 <= x <= 23)
        z3 = sum(1 for x in rec.front if 24 <= x <= 35)
        odd_counts.append(odd)
        large_counts.append(large)
        zones.append((z1, z2, z3))
    odd_arr = np.array(odd_counts)
    large_arr = np.array(large_counts)
    z_arr = np.array(zones)
    return {
        "odd_mean": float(odd_arr.mean()),
        "odd_std": float(odd_arr.std()),
        "large_mean": float(large_arr.mean()),
        "large_std": float(large_arr.std()),
        "zone_mean": z_arr.mean(axis=0).tolist(),
    }


__all__ = [
    "FEATURE_NAMES",
    "N_FEATURES",
    "FeatureFrame",
    "build_features",
    "parity_large_zone_stats",
]
