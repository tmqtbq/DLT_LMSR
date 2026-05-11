"""滚动窗口回测。

在时刻 t,用过去 window 期历史构建特征和概率分布,
对第 t+1 期进行预测,并与真实开奖对比。

诚实指标(全部和"均匀随机基线"并列展示):
  - hit_front_mean : 每期在前区命中号码数期望(理论 = 5/35*5 = 0.714)
  - hit_back_mean  : 每期在后区命中号码数期望(理论 = 2/12*2 ≈ 0.333)
  - loglik_front   : 对真实命中号码的对数似然 Σ ln p_i
  - loglik_back    : 同上,后区
  - win_rate       : 至少命中 2 前区 + 1 后区(小奖近似)的期数比例
  - kl_front       : 预测分布平均 KL(越大说明信号越强,但不代表越准)

回测后与"均匀随机猜测"的理论/采样基线对比,如果 loglik 没有显著高于基线,
就证明了:**号码不可预测**。这恰恰是一份负责任的输出。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import BACK_PICK, BACK_POOL, FRONT_PICK, FRONT_POOL
from .features import build_features
from .fetcher import DrawRecord
from .model import DEFAULT_WEIGHTS, compute_probability
from .predictor import _topk


@dataclass
class BacktestResult:
    n_periods: int
    window: int
    b: float
    strategy: str
    # 模型指标
    hit_front_mean: float
    hit_back_mean: float
    loglik_front: float
    loglik_back: float
    win_rate: float
    kl_front_mean: float
    kl_back_mean: float
    # 基线
    base_hit_front_mean: float
    base_hit_back_mean: float
    base_loglik_front: float
    base_loglik_back: float
    base_win_rate: float
    # 逐期细节(可选)
    per_period: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"回测期数         : {self.n_periods}",
            f"滑动窗口         : {self.window}",
            f"温度 b / 策略    : {self.b} / {self.strategy}",
            "",
            "指标              |   模型     |   均匀基线  |  差值",
            "----------------------------------------------------",
            f"前区命中均值      | {self.hit_front_mean:8.4f} | {self.base_hit_front_mean:8.4f} | {self.hit_front_mean - self.base_hit_front_mean:+.4f}",
            f"后区命中均值      | {self.hit_back_mean:8.4f} | {self.base_hit_back_mean:8.4f} | {self.hit_back_mean - self.base_hit_back_mean:+.4f}",
            f"前区对数似然      | {self.loglik_front:8.4f} | {self.base_loglik_front:8.4f} | {self.loglik_front - self.base_loglik_front:+.4f}",
            f"后区对数似然      | {self.loglik_back:8.4f} | {self.base_loglik_back:8.4f} | {self.loglik_back - self.base_loglik_back:+.4f}",
            f"至少2前+1后命中率 | {self.win_rate:8.4f} | {self.base_win_rate:8.4f} | {self.win_rate - self.base_win_rate:+.4f}",
            "",
            f"KL(前)均值 = {self.kl_front_mean:.4f}   KL(后)均值 = {self.kl_back_mean:.4f}",
        ]
        return "\n".join(lines)


def _hit_count(pred: tuple[int, ...], actual: tuple[int, ...]) -> int:
    return len(set(pred) & set(actual))


def _log_prob_of_actual(p: np.ndarray, actual: tuple[int, ...]) -> float:
    eps = 1e-12
    idx = [x - 1 for x in actual]
    return float(np.sum(np.log(np.clip(p[idx], eps, 1.0))))


def run_backtest(
    history: list[DrawRecord],
    window: int = 200,
    b: float = 1.0,
    strategy: str = "topk",
    weights: dict[str, float] | None = None,
    max_periods: int | None = None,
    keep_per_period: bool = False,
) -> BacktestResult:
    if len(history) <= window + 1:
        raise ValueError(f"历史期数 {len(history)} 不足以支持 window={window} 的回测")
    w = weights or DEFAULT_WEIGHTS
    start = window
    end = len(history)
    if max_periods is not None:
        end = min(end, start + max_periods)

    hits_f: list[int] = []
    hits_b: list[int] = []
    ll_f: list[float] = []
    ll_b: list[float] = []
    wins: list[int] = []
    kls_f: list[float] = []
    kls_b: list[float] = []
    per_period: list[dict] = []

    base_hits_f: list[int] = []
    base_hits_b: list[int] = []
    base_ll_f: list[float] = []
    base_ll_b: list[float] = []
    base_wins: list[int] = []

    uniform_f = np.full(FRONT_POOL, 1.0 / FRONT_POOL)
    uniform_b = np.full(BACK_POOL, 1.0 / BACK_POOL)

    import random as _rand
    rng = _rand.Random(12345)

    for t in range(start, end):
        window_hist = history[t - window : t]
        actual = history[t]

        ff = build_features(window_hist, is_front=True)
        fb = build_features(window_hist, is_front=False)
        pf = compute_probability(ff, b=b, weights=w)
        pb = compute_probability(fb, b=b, weights=w)

        # 模型预测号码(回测固定使用 topk,避免采样噪声掩盖信号)
        pred_f = _topk(pf.p, FRONT_PICK)
        pred_b = _topk(pb.p, BACK_PICK)
        hf = _hit_count(pred_f, actual.front)
        hb = _hit_count(pred_b, actual.back)
        hits_f.append(hf)
        hits_b.append(hb)
        ll_f.append(_log_prob_of_actual(pf.p, actual.front))
        ll_b.append(_log_prob_of_actual(pb.p, actual.back))
        wins.append(1 if (hf >= 2 and hb >= 1) else 0)
        kls_f.append(pf.kl)
        kls_b.append(pb.kl)

        # 均匀随机基线:抽一注随机票,跟模型对等
        base_pred_f = tuple(sorted(rng.sample(range(1, FRONT_POOL + 1), FRONT_PICK)))
        base_pred_b = tuple(sorted(rng.sample(range(1, BACK_POOL + 1), BACK_PICK)))
        bhf = _hit_count(base_pred_f, actual.front)
        bhb = _hit_count(base_pred_b, actual.back)
        base_hits_f.append(bhf)
        base_hits_b.append(bhb)
        base_ll_f.append(_log_prob_of_actual(uniform_f, actual.front))
        base_ll_b.append(_log_prob_of_actual(uniform_b, actual.back))
        base_wins.append(1 if (bhf >= 2 and bhb >= 1) else 0)

        if keep_per_period:
            per_period.append(
                {
                    "issue": actual.issue,
                    "pred_front": pred_f,
                    "pred_back": pred_b,
                    "actual_front": actual.front,
                    "actual_back": actual.back,
                    "hit_front": hf,
                    "hit_back": hb,
                    "kl_front": pf.kl,
                    "kl_back": pb.kl,
                }
            )

    _ = strategy  # 当前回测始终用 topk,strategy 留作未来扩展
    return BacktestResult(
        n_periods=len(hits_f),
        window=window,
        b=b,
        strategy=strategy,
        hit_front_mean=float(np.mean(hits_f)),
        hit_back_mean=float(np.mean(hits_b)),
        loglik_front=float(np.mean(ll_f)),
        loglik_back=float(np.mean(ll_b)),
        win_rate=float(np.mean(wins)),
        kl_front_mean=float(np.mean(kls_f)),
        kl_back_mean=float(np.mean(kls_b)),
        base_hit_front_mean=float(np.mean(base_hits_f)),
        base_hit_back_mean=float(np.mean(base_hits_b)),
        base_loglik_front=float(np.mean(base_ll_f)),
        base_loglik_back=float(np.mean(base_ll_b)),
        base_win_rate=float(np.mean(base_wins)),
        per_period=per_period,
    )


__all__ = ["BacktestResult", "run_backtest"]
